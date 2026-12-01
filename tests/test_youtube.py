import pytest

from flask_api.youtube import YouTubeClient, YouTubeError


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.ok = 200 <= status < 300

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        return self.responses.pop(0)


def comment(text):
    return {
        "snippet": {
            "topLevelComment": {
                "snippet": {"textOriginal": text, "likeCount": 2, "publishedAt": "2025-01-01T00:00:00Z"}
            }
        }
    }


def make_client(responses):
    client = YouTubeClient("secret-key")
    client.session = FakeSession(responses)
    return client


def test_comments_follow_pagination_until_limit():
    client = make_client(
        [
            FakeResponse({"items": [comment("a"), comment("b")], "nextPageToken": "p2"}),
            FakeResponse({"items": [comment("c"), comment("d")], "nextPageToken": "p3"}),
        ]
    )
    result = client.comments("dQw4w9WgXcQ", limit=3)

    assert [c["text"] for c in result] == ["a", "b", "c"]
    assert client.session.calls[1][1]["pageToken"] == "p2"
    # The second page only asks for what is still missing.
    assert client.session.calls[1][1]["maxResults"] == 1


def test_comments_stop_when_no_next_page():
    client = make_client([FakeResponse({"items": [comment("a")]})])
    assert len(client.comments("dQw4w9WgXcQ", limit=100)) == 1
    assert len(client.session.calls) == 1


def test_errors_do_not_leak_details():
    client = make_client([FakeResponse({"error": {"message": "key=secret-key invalid"}}, 403)])
    with pytest.raises(YouTubeError) as exc:
        client.video_info("dQw4w9WgXcQ")
    assert exc.value.status == 403
    assert "secret-key" not in str(exc.value)


def test_missing_api_key():
    client = YouTubeClient(None)
    with pytest.raises(YouTubeError) as exc:
        client.video_info("dQw4w9WgXcQ")
    assert exc.value.status == 503
