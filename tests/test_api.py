from conftest import VIDEO_ID

PNG_MAGIC = b"\x89PNG"


def test_health_is_public(app_factory):
    client = app_factory(api_key="secret")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_api_key_required_when_configured(app_factory):
    client = app_factory(api_key="secret")
    body = {"comments": ["great video"]}

    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "secret"}).status_code == 200


def test_predict_returns_labels_and_summary(client):
    response = client.post("/predict", json={"comments": ["I love it", "I hate it", "ok"]})
    assert response.status_code == 200
    data = response.json
    assert [p["sentiment"] for p in data["predictions"]] == [1, -1, 0]
    assert [p["label"] for p in data["predictions"]] == ["positive", "negative", "neutral"]
    assert data["summary"] == {"total": 3, "counts": {"1": 1, "0": 1, "-1": 1}, "score": 0.0}


def test_predict_validation(client):
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"comments": "not a list"}).status_code == 400
    assert client.post("/predict", json={"comments": [1, 2]}).status_code == 400
    assert client.post("/predict", data="not json", content_type="text/plain").status_code == 400
    assert client.post("/predict", json={"comments": ["x"] * 51}).status_code == 413


def test_invalid_video_id_is_rejected(client):
    for bad in ["", "short", "abc&key=evil", "../../../../x", None, 12345678901]:
        response = client.post("/video-info", json={"videoId": bad})
        assert response.status_code == 400, bad


def test_video_info_and_comments(client):
    assert client.post("/video-info", json={"videoId": VIDEO_ID}).json["title"] == "Test video"

    response = client.post("/comments", json={"videoId": VIDEO_ID, "limit": 2})
    assert response.status_code == 200
    assert response.json["total"] == 2


def test_comments_rejects_unknown_order(client):
    response = client.post("/comments", json={"videoId": VIDEO_ID, "order": "random"})
    assert response.status_code == 400


def test_analyze_combines_fetch_and_predict(client):
    response = client.post("/analyze", json={"videoId": VIDEO_ID})
    assert response.status_code == 200
    data = response.json
    assert data["video"]["id"] == VIDEO_ID
    assert data["summary"]["counts"] == {"1": 1, "0": 1, "-1": 1}
    assert {c["label"] for c in data["comments"]} == {"positive", "negative", "neutral"}


def test_generate_chart(client):
    response = client.post("/generate_chart", json={"sentiment_counts": {"1": 5, "0": 2, "-1": 1}})
    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(PNG_MAGIC)

    empty = client.post("/generate_chart", json={"sentiment_counts": {"1": 0, "0": 0, "-1": 0}})
    assert empty.status_code == 400


def test_generate_wordcloud(client):
    response = client.post(
        "/generate_wordcloud", json={"comments": ["amazing tutorial", "great explanation thanks"]}
    )
    assert response.status_code == 200
    assert response.data.startswith(PNG_MAGIC)


def test_generate_trend_graph(client):
    points = [
        {"published_at": "2025-01-01T10:00:00Z", "sentiment": 1},
        {"published_at": "2025-03-01T10:00:00Z", "sentiment": -1},
        {"published_at": "2025-05-01T10:00:00Z", "sentiment": 0},
    ]
    response = client.post("/generate_trend_graph", json={"sentiment_data": points})
    assert response.status_code == 200
    assert response.data.startswith(PNG_MAGIC)

    bad = client.post("/generate_trend_graph", json={"sentiment_data": [{"foo": 1}]})
    assert bad.status_code == 400


def test_rate_limit(app_factory):
    client = app_factory(rate_limit="2/minute")
    body = {"comments": ["ok"]}
    assert client.post("/predict", json=body).status_code == 200
    assert client.post("/predict", json=body).status_code == 200
    assert client.post("/predict", json=body).status_code == 429


def test_unknown_route_returns_json(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert "error" in response.json
