# 連続行動空間向け PPO 開発用 Dev Container Dockerfile
FROM python:3.10-slim

# uv のインストール
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# システム依存パッケージ（Git・ビルドツール等）の導入
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspaces/cleanrl-ppo-refactored

# uv のキャッシュと仮想環境設定
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
