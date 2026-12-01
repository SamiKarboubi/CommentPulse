<div align="center">

# CommentPulse

**Take the pulse of any YouTube comment section.**

A Chrome extension backed by an end-to-end MLOps pipeline that classifies YouTube comments
as positive, neutral or negative, then turns them into a sentiment score, trends and keywords
in a single click.

[![CI](https://github.com/SamiKarboubi/Youtube-Sentiment-Insights/actions/workflows/ci.yml/badge.svg)](https://github.com/SamiKarboubi/Youtube-Sentiment-Insights/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-9ACD32)
![MLflow](https://img.shields.io/badge/MLflow-3.11-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-3.67-13ADC7?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-ECR%20%7C%20EC2%20%7C%20S3%20%7C%20SSM-FF9900?logo=amazonwebservices&logoColor=white)

[Features](#features) ·
[Architecture](#architecture) ·
[Quick start](#quick-start) ·
[ML pipeline](#ml-pipeline) ·
[API](#api-reference) ·
[AWS deployment](#deploying-to-aws) ·
[Security](#security)

</div>

---

## Overview

Reading thousands of comments to know how an audience feels about a video does not scale.
CommentPulse fetches a video's comments through the YouTube Data API, cleans them with an NLP
pipeline, classifies them with a TF-IDF + LightGBM model, and shows the result directly in a
browser popup.

The project covers the full lifecycle of a production ML system:

| Stage | Tooling |
| --- | --- |
| Experimentation | Jupyter notebooks, MLflow tracking (7 experiments: BoW vs TF-IDF, n-grams, vocabulary size, imbalance handling, XGBoost, LightGBM, stacking) |
| Reproducible training | DVC pipeline driven by `params.yaml` |
| Model management | MLflow Model Registry with aliases (`@staging`, `@production`) |
| Serving | Flask API behind Gunicorn, packaged with Docker |
| Delivery | GitHub Actions: lint, tests and image build on every push, then deployment to AWS |
| Client | Chrome extension (Manifest V3) |

## Features

**Chrome extension**
- One-click analysis of any video, Short or live replay (`watch`, `shorts`, `live`, `youtu.be`)
- Overall **sentiment score** from -1 to +1 with a verdict ("Mostly positive", "Mixed", ...)
- Positive / neutral / negative breakdown with a distribution chart
- **Sentiment trend over time** (daily or monthly, depending on the comment date range)
- **Word cloud** of the most frequent terms
- Most-liked comments, filterable by sentiment
- **CSV export** of every analyzed comment
- Settings page: API URL, optional API key, number of comments, sort order (relevance or newest)

**API**
- `/analyze` fetches and classifies a video's comments in a single request
- Model loaded from the **MLflow registry** in production, or from local DVC artifacts in development
- Charts rendered server-side (thread-safe matplotlib)
- Rate limiting, optional API key, strict input validation, JSON errors and a health check

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        EXT[Chrome extension<br/>popup + settings]
    end

    subgraph AWS
        direction TB
        EC2[EC2<br/>Docker: Gunicorn + Flask API]
        ECR[(Amazon ECR)]
        S3[(S3<br/>MLflow artifacts)]
        MLF[MLflow tracking server<br/>+ Model Registry]
        SSM[SSM Parameter Store<br/>secrets]
    end

    YT[YouTube Data API v3]

    EXT -- "POST /analyze" --> EC2
    EC2 -- comments --> YT
    EC2 -- "models:/youtube_comments_model@staging" --> MLF
    MLF --- S3
    ECR -- image --> EC2
    SSM -- env file --> EC2

    subgraph CICD [GitHub Actions]
        CI[Lint, tests,<br/>Docker build] --> CD[Push to ECR<br/>deploy via SSM]
    end
    CD --> ECR
    CD --> EC2
```

The YouTube API key lives only on the server: the extension never sees it.

## Model

Comments are lowercased, stripped of symbols, filtered from stop words (negations such as *not*,
*no* and *but* are kept because they flip sentiment) and lemmatized. The **same function** is used
at training and serving time (`src/utils/text.py`), which rules out training/serving skew.

| Component | Choice |
| --- | --- |
| Features | TF-IDF, 1 to 3-grams, 1,000 features |
| Classifier | LightGBM, multiclass, class-balanced weights |
| Labels | `1` positive, `0` neutral, `-1` negative |
| Training data | ~37k labelled Reddit comments ([source](https://github.com/Himanshu-1703/reddit-sentiment-analysis)) |

Test-set results (7,359 held-out comments, stratified split) from the current pipeline:

| Accuracy | Macro F1 | Weighted F1 |
| :---: | :---: | :---: |
| 0.755 | 0.735 | 0.753 |

`dvc metrics show` prints the full per-class report after a run.

## Repository structure

```
.
├── flask_api/                 # Inference API
│   ├── app.py                 #   app factory, routes, security
│   ├── config.py              #   settings from environment variables
│   ├── model_service.py       #   model loading (MLflow registry or local) and prediction
│   ├── youtube.py             #   YouTube Data API client
│   ├── charts.py              #   donut, trend and word cloud rendering
│   └── main.py                #   Gunicorn / dev-server entry point
├── src/                       # DVC pipeline stages
│   ├── data/                  #   ingestion, preprocessing
│   ├── model/                 #   training, evaluation (MLflow), registration
│   └── utils/                 #   shared text cleaning, logging, params
├── yt-chrome-plugin-frontend/ # Chrome extension (Manifest V3)
├── notebooks/                 # EDA and the 7 modelling experiments
├── tests/                     # pytest suite (API, YouTube client, preprocessing)
├── deploy/                    # EC2 deploy script and IAM policies
├── .github/workflows/         # ci.yml, deploy.yml
├── dvc.yaml · params.yaml     # pipeline definition and hyperparameters
├── Dockerfile · docker-compose.yml
└── requirements.txt · requirements-dev.txt
```

## Quick start

### Prerequisites

- Python 3.11+ (3.13 recommended)
- A [YouTube Data API v3 key](https://console.cloud.google.com/apis/credentials)
- Google Chrome
- Docker (optional)

### 1. Install and configure

```bash
git clone https://github.com/SamiKarboubi/Youtube-Sentiment-Insights.git
cd Youtube-Sentiment-Insights

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env               # then set YOUTUBE_API_KEY
```

### 2. Train the model

```bash
dvc repro
```

This downloads the dataset, trains the model and writes `lgbm_model.pkl` and
`tfidf_vectorizer.pkl`. With no `MLFLOW_TRACKING_URI`, runs are logged to a local MLflow store
(`mlflow ui` to browse them).

### 3. Run the API

```bash
python -m flask_api.main           # http://localhost:5000
```

or with Docker:

```bash
docker compose up --build
```

```bash
curl http://localhost:5000/health
```

### 4. Load the extension

1. Open `chrome://extensions` and enable **Developer mode**
2. Click **Load unpacked** and select `yt-chrome-plugin-frontend/`
3. Open any YouTube video and click the CommentPulse icon

The extension talks to `http://localhost:5000` by default. To use a deployed API, open the
extension's settings (gear icon) and set its URL and, if configured, its API key.

## ML pipeline

```mermaid
flowchart LR
    A[data_ingestion] --> B[data_preprocessing] --> C[model_building] --> D[model_evaluation] --> E[model_registration]
```

| Stage | Output |
| --- | --- |
| `data_ingestion` | Cleaned, stratified train/test split in `data/raw/` |
| `data_preprocessing` | Normalized text in `data/interim/` |
| `model_building` | `tfidf_vectorizer.pkl`, `lgbm_model.pkl` |
| `model_evaluation` | `reports/metrics.json`, confusion matrix, MLflow run with model and signature |
| `model_registration` | New version of `youtube_comments_model` with the `staging` alias |

Hyperparameters live in `params.yaml`. Change one and `dvc repro` reruns only the affected stages.
Use `dvc params diff` and `dvc metrics diff` to compare against the last commit.

To track against a remote MLflow server (for example on EC2 with S3 artifacts):

```bash
export MLFLOW_TRACKING_URI=http://<mlflow-host>:5000
dvc repro
```

Promote a model to production by moving an alias, without rebuilding the image:

```python
from mlflow import MlflowClient

MlflowClient().set_registered_model_alias("youtube_comments_model", "production", version=3)
```

then set `MLFLOW_MODEL_URI=models:/youtube_comments_model@production` on the server.

## API reference

All endpoints accept and return JSON (charts return `image/png`). When `API_KEY` is set, every
endpoint except `/` and `/health` requires an `X-API-Key` header.

| Method | Endpoint | Body | Returns |
| --- | --- | --- | --- |
| `GET` | `/health` | | Status and model source |
| `POST` | `/analyze` | `{videoId, limit?, order?}` | Video info, summary, classified comments |
| `POST` | `/predict` | `{comments: [str]}` | Label per comment and summary |
| `POST` | `/video-info` | `{videoId}` | Title, channel, views, likes, comment count |
| `POST` | `/comments` | `{videoId, limit?, order?}` | Raw comments (text, likes, date) |
| `POST` | `/generate_chart` | `{sentiment_counts: {"1", "0", "-1"}}` | Donut chart |
| `POST` | `/generate_trend_graph` | `{sentiment_data: [{published_at, sentiment}]}` | Sentiment over time |
| `POST` | `/generate_wordcloud` | `{comments: [str]}` | Word cloud |

`order` is `relevance` (default) or `time`. `limit` is capped by `MAX_COMMENTS`.

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"comments": ["This tutorial saved my day", "Worst explanation ever"]}'
```

```json
{
  "predictions": [
    {"comment": "This tutorial saved my day", "sentiment": 1, "label": "positive"},
    {"comment": "Worst explanation ever", "sentiment": -1, "label": "negative"}
  ],
  "summary": {"total": 2, "counts": {"1": 1, "0": 0, "-1": 1}, "score": 0.0}
}
```

The score is the mean label, from -1 (all negative) to +1 (all positive).

## Configuration

Everything is configured through environment variables (see [`.env.example`](.env.example)).

| Variable | Default | Description |
| --- | --- | --- |
| `YOUTUBE_API_KEY` | | YouTube Data API v3 key (required for video endpoints) |
| `API_KEY` | | Optional shared secret checked against the `X-API-Key` header |
| `MLFLOW_TRACKING_URI` | | Set to load the model from the MLflow registry |
| `MLFLOW_MODEL_URI` | `models:/youtube_comments_model@staging` | Registry model to serve |
| `MODEL_PATH` / `VECTORIZER_PATH` | `./lgbm_model.pkl` / `./tfidf_vectorizer.pkl` | Local artifacts |
| `CORS_ORIGINS` | any `chrome-extension://` origin | Comma-separated allowed origins (regex) |
| `RATE_LIMIT` | `60/minute` | Per-IP limit ([syntax](https://flask-limiter.readthedocs.io/en/stable/configuration.html#rate-limit-string-notation)) |
| `RATE_LIMIT_STORAGE_URI` | `memory://` | Use `redis://...` to share limits across workers and instances |
| `MAX_COMMENTS` | `1000` | Maximum comments per request |
| `TRUST_PROXY` | `false` | Trust `X-Forwarded-For` (behind an ALB or a reverse proxy) |

## Deploying to AWS

The workflow [`deploy.yml`](.github/workflows/deploy.yml) ships every green build of `main` to AWS:

1. **Build and push**: GitHub Actions assumes an IAM role through **OIDC** (no long-lived AWS keys
   in GitHub), builds the image and pushes it to **Amazon ECR**, tagged with the commit SHA.
2. **Deploy**: it runs [`deploy/deploy.sh`](deploy/deploy.sh) on the EC2 instance through
   **SSM Run Command** (no SSH port open). The script pulls the image, renders the secrets
   from **SSM Parameter Store** into a root-only env file, starts the new container (read-only
   file system, no Linux capabilities) and **rolls back** automatically if it never turns healthy.
3. **Smoke test**: `GET /health` on the public URL.

The model itself is not baked into the image: the API pulls `models:/youtube_comments_model@staging`
from the MLflow registry, whose artifacts live on **S3**.

### One-time setup

1. **ECR**: create a repository, for example `commentpulse-api`.
2. **EC2**: an Amazon Linux 2023 or Ubuntu instance with Docker, the AWS CLI and the SSM agent.
   Attach an instance profile with [`deploy/iam/ec2-instance-policy.json`](deploy/iam/ec2-instance-policy.json)
   plus the managed `AmazonSSMManagedInstanceCore` policy.
3. **Secrets**: store the runtime configuration as SecureString parameters under `/commentpulse/api/`:
   ```bash
   aws ssm put-parameter --name /commentpulse/api/YOUTUBE_API_KEY --type SecureString --value "..."
   aws ssm put-parameter --name /commentpulse/api/API_KEY --type SecureString --value "..."
   aws ssm put-parameter --name /commentpulse/api/MLFLOW_TRACKING_URI --type String --value "http://..."
   ```
4. **GitHub OIDC**: add the `token.actions.githubusercontent.com` identity provider in IAM and
   create a role with [`github-oidc-trust-policy.json`](deploy/iam/github-oidc-trust-policy.json)
   and [`github-deploy-policy.json`](deploy/iam/github-deploy-policy.json). The trust policy only
   accepts jobs running in this repository's `production` environment.
5. **GitHub**: create a `production` environment (optionally with required reviewers) and set
   these repository variables:

   | Variable | Example |
   | --- | --- |
   | `AWS_DEPLOY_ENABLED` | `true` |
   | `AWS_REGION` | `eu-west-3` |
   | `AWS_ROLE_ARN` | `arn:aws:iam::123456789012:role/commentpulse-deploy` |
   | `ECR_REPOSITORY` | `commentpulse-api` |
   | `EC2_INSTANCE_ID` | `i-0123456789abcdef0` |
   | `API_BASE_URL` | `https://api.example.com` |

Until `AWS_DEPLOY_ENABLED` is `true`, the deploy workflow is skipped and only CI runs.

For production traffic, put an **Application Load Balancer** with an ACM certificate (or a reverse
proxy such as Caddy) in front of the container so the extension talks to the API over HTTPS, and
keep port 5000 closed to the internet in the security group.

## Security

- **No secrets in the repository**: keys are read from the environment, `.env` is git-ignored,
  production secrets come from SSM Parameter Store and CI uses short-lived OIDC credentials.
- **The YouTube key never leaves the server**; upstream errors are not forwarded to clients.
- **Input validation**: video IDs are checked against `^[A-Za-z0-9_-]{11}$` and sent as query
  parameters (no URL injection); request size, comment count and comment length are bounded.
- **Abuse protection**: per-IP rate limiting and an optional API key compared in constant time.
- **No debug server**: production runs Gunicorn as a non-root user; the Werkzeug debugger is never
  enabled.
- **Restricted CORS** and hardening headers (`nosniff`, `DENY` framing, `no-store`).
- **Container hardening**: read-only root file system, all capabilities dropped,
  `no-new-privileges`, health check with automatic rollback.
- **Extension**: minimal permissions (`activeTab`, `storage`). Remote hosts are requested at
  runtime only for the configured API. Comment text is rendered with `textContent` only, and the
  CSV export neutralizes spreadsheet formula injection.
- **Safe CI/CD**: deployments only run for commits pushed to this repository, never for code from
  forks.

## Development

```bash
pytest              # test suite (no model or API key needed)
ruff check .        # lint
ruff format .       # format
```

CI runs the same checks plus a Docker build on every push and pull request.

## Acknowledgements

- Labelled dataset: [Himanshu-1703/reddit-sentiment-analysis](https://github.com/Himanshu-1703/reddit-sentiment-analysis)
- Comments and video metadata: [YouTube Data API v3](https://developers.google.com/youtube/v3)
