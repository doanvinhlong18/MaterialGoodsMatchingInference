FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev
ENV PATH="/opt/venv/bin:$PATH" MODEL_DIRECTORY=/app/models/mmbert_joint_full
EXPOSE 8095
CMD ["uvicorn", "joint_matcher.app:app", "--host", "0.0.0.0", "--port", "8095", "--no-access-log"]
