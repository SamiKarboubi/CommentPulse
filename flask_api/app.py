"""CommentPulse inference API."""

from __future__ import annotations

import hmac
import logging

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from flask_api import charts
from flask_api.config import Settings
from flask_api.model_service import LABELS, SentimentPredictor, load_model, summarize
from flask_api.youtube import YouTubeClient, YouTubeError, is_valid_video_id

__version__ = "2.0.0"

logger = logging.getLogger(__name__)

PUBLIC_ENDPOINTS = {"index", "health"}
MAX_COMMENT_LENGTH = 5000
ALLOWED_ORDERS = {"relevance", "time"}


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def _body() -> dict:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("Request body must be a JSON object")
    return data


def _video_id(data: dict) -> str:
    video_id = data.get("videoId")
    if not is_valid_video_id(video_id):
        raise ApiError("A valid 11-character 'videoId' is required")
    return video_id


def _limit(data: dict, maximum: int) -> int:
    raw = data.get("limit", data.get("MAX_COMMENTS", maximum))
    try:
        limit = int(raw)
    except (TypeError, ValueError):
        raise ApiError("'limit' must be an integer") from None
    return max(1, min(limit, maximum))


def _order(data: dict) -> str:
    order = data.get("order", "relevance")
    if order not in ALLOWED_ORDERS:
        raise ApiError("'order' must be 'relevance' or 'time'")
    return order


def _comments(data: dict, maximum: int) -> list[str]:
    comments = data.get("comments")
    if not isinstance(comments, list) or not comments:
        raise ApiError("'comments' must be a non-empty list of strings")
    if len(comments) > maximum:
        raise ApiError(f"Too many comments (maximum {maximum})", 413)
    if not all(isinstance(comment, str) for comment in comments):
        raise ApiError("'comments' must only contain strings")
    return [comment[:MAX_COMMENT_LENGTH] for comment in comments]


def create_app(
    settings: Settings | None = None,
    model: SentimentPredictor | None = None,
    youtube: YouTubeClient | None = None,
) -> Flask:
    settings = settings or Settings()

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_request_bytes
    app.json.sort_keys = False

    if settings.trust_proxy:
        # Behind an AWS ALB / reverse proxy: use X-Forwarded-For for the client IP.
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

    CORS(app, origins=settings.cors_origins, allow_headers=["Content-Type", "X-API-Key"])
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=[settings.rate_limit],
        storage_uri=settings.rate_limit_storage_uri,
    )

    model = model or load_model(settings)
    youtube = youtube or YouTubeClient(settings.youtube_api_key, settings.youtube_timeout)

    # ── Security ─────────────────────────────────────────────────────────────
    @app.before_request
    def require_api_key():
        if not settings.api_key or request.method == "OPTIONS":
            return None
        if request.endpoint in PUBLIC_ENDPOINTS:
            return None
        provided = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(provided.encode(), settings.api_key.encode()):
            return jsonify(error="Invalid or missing API key"), 401
        return None

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ── Errors ───────────────────────────────────────────────────────────────
    @app.errorhandler(ApiError)
    def handle_api_error(error: ApiError):
        return jsonify(error=error.message), error.status

    @app.errorhandler(YouTubeError)
    def handle_youtube_error(error: YouTubeError):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(HTTPException)
    def handle_http_error(error: HTTPException):
        return jsonify(error=error.description), error.code

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        logger.exception("Unhandled error on %s", request.path)
        return jsonify(error="Internal server error"), 500

    # ── Routes ───────────────────────────────────────────────────────────────
    @app.get("/")
    @limiter.exempt
    def index():
        return jsonify(
            name="CommentPulse API",
            version=__version__,
            endpoints=[
                "GET /health",
                "POST /video-info",
                "POST /comments",
                "POST /predict",
                "POST /analyze",
                "POST /generate_chart",
                "POST /generate_wordcloud",
                "POST /generate_trend_graph",
            ],
        )

    @app.get("/health")
    @limiter.exempt
    def health():
        return jsonify(
            status="ok",
            model_source=model.source,
            youtube_configured=bool(settings.youtube_api_key),
        )

    @app.post("/video-info")
    def video_info():
        return jsonify(youtube.video_info(_video_id(_body())))

    @app.post("/comments")
    def comments():
        data = _body()
        items = youtube.comments(_video_id(data), _limit(data, settings.max_comments), _order(data))
        return jsonify(comments=items, total=len(items))

    @app.post("/predict")
    def predict():
        texts = _comments(_body(), settings.max_comments)
        labels = model.predict(texts)
        return jsonify(
            predictions=[
                {"comment": text, "sentiment": label, "label": LABELS.get(label, "unknown")}
                for text, label in zip(texts, labels, strict=True)
            ],
            summary=summarize(labels),
        )

    @app.post("/analyze")
    def analyze():
        """Fetch a video's comments and classify them in a single call."""
        data = _body()
        video_id = _video_id(data)
        video = youtube.video_info(video_id)
        items = youtube.comments(video_id, _limit(data, settings.max_comments), _order(data))
        if not items:
            raise ApiError("This video has no comments to analyze", 404)

        labels = model.predict([item["text"] for item in items])
        for item, label in zip(items, labels, strict=True):
            item["sentiment"] = label
            item["label"] = LABELS.get(label, "unknown")
        return jsonify(video=video, summary=summarize(labels), comments=items)

    @app.post("/generate_chart")
    def generate_chart():
        counts = _body().get("sentiment_counts")
        if not isinstance(counts, dict):
            raise ApiError("'sentiment_counts' must be an object like {'1': 10, '0': 5, '-1': 2}")
        try:
            clean = {key: max(0, int(counts.get(key, 0))) for key in ("1", "0", "-1")}
            image = charts.sentiment_donut(clean)
        except (TypeError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
        return send_file(image, mimetype="image/png")

    @app.post("/generate_wordcloud")
    def generate_wordcloud():
        texts = _comments(_body(), settings.max_comments)
        try:
            image = charts.word_cloud(texts)
        except ValueError as exc:
            raise ApiError(str(exc)) from exc
        return send_file(image, mimetype="image/png")

    @app.post("/generate_trend_graph")
    def generate_trend_graph():
        points = _body().get("sentiment_data")
        if not isinstance(points, list) or not points:
            raise ApiError("'sentiment_data' must be a list of {published_at, sentiment}")
        if len(points) > settings.max_comments:
            raise ApiError(f"Too many points (maximum {settings.max_comments})", 413)
        if not all(isinstance(point, dict) for point in points):
            raise ApiError("Each item of 'sentiment_data' must be an object")
        try:
            image = charts.sentiment_trend(points)
        except ValueError as exc:
            raise ApiError(str(exc)) from exc
        return send_file(image, mimetype="image/png")

    return app
