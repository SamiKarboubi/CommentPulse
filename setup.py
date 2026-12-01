from setuptools import find_packages, setup

setup(
    name="commentpulse",
    version="2.0.0",
    description="Sentiment analysis of YouTube comments: DVC/MLflow pipeline, API and Chrome extension.",
    packages=find_packages(include=["src", "src.*", "flask_api", "flask_api.*"]),
    python_requires=">=3.11",
)
