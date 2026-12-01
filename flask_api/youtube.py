"""Thin client for the YouTube Data API v3.

The API key stays on the server: the browser extension never sees it.
"""

from __future__ import annotations

import re

import requests

API_BASE = "https://www.googleapis.com/youtube/v3"
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
PAGE_SIZE = 100  # maximum allowed by the commentThreads endpoint


class YouTubeError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def is_valid_video_id(video_id: object) -> bool:
    return isinstance(video_id, str) and bool(VIDEO_ID_PATTERN.match(video_id))


class YouTubeClient:
    def __init__(self, api_key: str | None, timeout: int = 10):
        self.api_key = api_key
        self.timeout = timeout
        self.session = requests.Session()

    def _get(self, endpoint: str, params: dict) -> dict:
        if not self.api_key:
            raise YouTubeError("YouTube API key is not configured on the server", 503)
        try:
            response = self.session.get(
                f"{API_BASE}/{endpoint}",
                params={**params, "key": self.api_key},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise YouTubeError("Could not reach the YouTube API") from exc

        if response.status_code == 400:
            raise YouTubeError("YouTube rejected the request (check the server's YOUTUBE_API_KEY)")
        if response.status_code == 404:
            raise YouTubeError("Video not found", 404)
        if response.status_code == 403:
            # Comments disabled, quota exceeded or invalid key. Don't forward details.
            raise YouTubeError("YouTube refused the request (comments disabled or quota exceeded)", 403)
        if not response.ok:
            raise YouTubeError(f"YouTube API error ({response.status_code})")
        return response.json()

    def video_info(self, video_id: str) -> dict:
        data = self._get("videos", {"part": "snippet,statistics", "id": video_id})
        items = data.get("items") or []
        if not items:
            raise YouTubeError("Video not found", 404)
        item = items[0]
        snippet, stats = item.get("snippet", {}), item.get("statistics", {})
        thumbnails = snippet.get("thumbnails", {})
        return {
            "id": video_id,
            "title": snippet.get("title"),
            "channel": snippet.get("channelTitle"),
            "published_at": snippet.get("publishedAt"),
            "thumbnail": (thumbnails.get("medium") or thumbnails.get("default") or {}).get("url"),
            "views": int(stats.get("viewCount", 0)),
            "likes": int(stats.get("likeCount", 0)),
            "comment_count": int(stats.get("commentCount", 0)),
        }

    def comments(self, video_id: str, limit: int, order: str = "relevance") -> list[dict]:
        """Fetch up to `limit` top-level comments, following pagination."""
        collected: list[dict] = []
        page_token = None
        while len(collected) < limit:
            params = {
                "part": "snippet",
                "videoId": video_id,
                "maxResults": min(PAGE_SIZE, limit - len(collected)),
                "order": order,
                "textFormat": "plainText",
            }
            if page_token:
                params["pageToken"] = page_token
            data = self._get("commentThreads", params)

            for item in data.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                collected.append(
                    {
                        "text": snippet.get("textOriginal", ""),
                        "likes": int(snippet.get("likeCount", 0)),
                        "published_at": snippet.get("publishedAt"),
                    }
                )

            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return collected[:limit]
