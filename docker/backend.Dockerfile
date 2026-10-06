FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-web.txt requirements-ai.txt ./

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        -r requirements-web.txt \
        -r requirements-ai.txt \
    && python -m pip check

COPY backend ./backend
COPY scripts ./scripts
COPY contracts ./contracts
COPY alembic ./alembic
COPY alembic.ini ./alembic.ini

RUN groupadd --system evomind \
    && useradd \
        --system \
        --gid evomind \
        --create-home \
        evomind \
    && mkdir -p \
        /app/datasets/uploads \
        /app/experiments/results \
        /app/artifacts/models/links \
        /app/artifacts/evaluations/final \
        /app/artifacts/evaluations/llm_guidance_development_v1 \
        /app/artifacts/evolution/searches \
        /app/artifacts/evolution/checkpoints \
    && chown -R evomind:evomind \
        /app/datasets \
        /app/experiments \
        /app/artifacts

USER evomind

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
