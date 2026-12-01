import pytest

from flask_api.app import create_app
from flask_api.config import Settings

VIDEO_ID = "dQw4w9WgXcQ"


class FakeModel:
    """Keyword-based stand-in for the LightGBM model."""

    source = "fake"

    def predict(self, comments):
        labels = []
        for comment in comments:
            text = comment.lower()
            if "love" in text or "great" in text:
                labels.append(1)
            elif "hate" in text or "bad" in text:
                labels.append(-1)
            else:
                labels.append(0)
        return labels


class FakeYouTube:
    def video_info(self, video_id):
        return {"id": video_id, "title": "Test video", "views": 1234, "comment_count": 3}

    def comments(self, video_id, limit, order="relevance"):
        items = [
            {"text": "I love this", "likes": 5, "published_at": "2025-01-01T10:00:00Z"},
            {"text": "This is bad", "likes": 1, "published_at": "2025-01-15T10:00:00Z"},
            {"text": "First", "likes": 0, "published_at": "2025-02-01T10:00:00Z"},
        ]
        return items[:limit]


def make_settings(**overrides):
    defaults = {
        "youtube_api_key": "test-key",
        "api_key": None,
        "mlflow_tracking_uri": None,
        "rate_limit": "1000/minute",
        "max_comments": 50,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def app_factory():
    def factory(**overrides):
        app = create_app(make_settings(**overrides), model=FakeModel(), youtube=FakeYouTube())
        app.testing = True
        return app.test_client()

    return factory


@pytest.fixture
def client(app_factory):
    return app_factory()
