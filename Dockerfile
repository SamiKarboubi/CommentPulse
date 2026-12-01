# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NLTK_DATA=/usr/local/share/nltk_data \
    MPLCONFIGDIR=/tmp/matplotlib \
    GUNICORN_CMD_ARGS="--workers 2 --threads 4 --timeout 120 --access-logfile -"

# libgomp1 is required by LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -m nltk.downloader -q -d "$NLTK_DATA" stopwords wordnet

COPY src/ src/
COPY flask_api/ flask_api/
# The vectorizer is versioned in git. The local model is optional (the glob makes the
# COPY succeed without it): in production the model comes from the MLflow registry.
COPY tfidf_vectorizer.pkl lgbm_model.pk[l] ./

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "flask_api.main:app"]
