# EvoMind Deployment

## Docker Services

EvoMind provides a Docker Compose runtime with:

- PostgreSQL
- Alembic migration service
- FastAPI API
- experiment worker
- evolution worker
- Next.js frontend

## Development Docker Setup

Create the local Docker environment file:

```bash
cp .env.docker.example .env.docker
```
