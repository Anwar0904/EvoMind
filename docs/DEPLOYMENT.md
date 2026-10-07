# EvoMind Deployment

## Development

Copy `.env.docker.example` to `.env.docker`, then run:

```bash
docker compose --env-file .env.docker config --quiet
docker compose --env-file .env.docker build
docker compose --env-file .env.docker up -d postgres migration api experiment-worker evolution-worker frontend
docker compose --env-file .env.docker ps -a
```

Postgres must be healthy, migration must exit 0, API/frontend must be healthy,
and both workers must remain running. The frontend is `http://localhost:3000`;
the API is `http://localhost:8000`. Development service ports bind to loopback,
with Postgres optionally exposed on 5433. Secure cookies are disabled for local
HTTP. Backend configuration for local Python uses `.env`; do not commit it.

The frontend uses browser-visible `NEXT_PUBLIC_API_BASE_URL` at **build time**.
Server-only `API_INTERNAL_URL=http://api:8000` connects route verification to
FastAPI inside Compose. `AUTH_COOKIE_NAME` must match between Next and FastAPI.
No signing secret belongs in the frontend environment. For local npm execution,
API_INTERNAL_URL falls back to the public API base URL.

## Production

Use Docker Compose 2.24.4+ for the production override's `!reset` directive:

```bash
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml config --quiet
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml build
docker compose --env-file .env.production -f docker-compose.yml -f docker-compose.production.yml up -d
```

Provide a private `.env.production` containing:

- `APP_ENVIRONMENT=production`
- strong non-development `POSTGRES_PASSWORD` and explicit DB/user names
- randomly generated `JWT_SECRET_KEY` of at least 32 characters (prefer 64)
- `COOKIE_SECURE=true`
- `FRONTEND_ORIGIN=https://app.your-domain.example`
- `NEXT_PUBLIC_API_BASE_URL=https://app.your-domain.example` when the edge sends
  `/api/v1/*` to FastAPI; otherwise use a same-site HTTPS API host
- `TRUSTED_HOSTS=["app.your-domain.example","api","127.0.0.1","localhost"]`
- matching `AUTH_COOKIE_NAME` if changing the default

The override enforces production mode/Secure cookies and requires origins,
trusted hosts, JWT keys, and a database password. It removes the published
PostgreSQL port. API/frontend ports stay bound to loopback for a host TLS proxy.
For a containerized proxy, explicitly join the service network. Do not publicly
publish Postgres or expose Docker's socket. Images run as non-root and workers
share only the required dataset/experiment/artifact volumes.

Use one public hostname where practical, with the edge routing `/api/v1/*` to
FastAPI and page/static requests to Next. Host-only cookies must reach both the
frontend server and API: sibling API subdomains with host-only cookies will not
make SSR auth work without an intentional proxy/cookie architecture change.
Keep the backend-only API_INTERNAL_URL pointing to the internal API. Preserve
the browser Origin header; production mutations require the configured origin.

Terminate TLS at a trusted reverse proxy, redirect HTTP at that edge, and set
HSTS there. The application does not add a blanket HTTPS redirect that could loop.
If forwarding HTTPS/client IPs to Uvicorn, configure `FORWARDED_ALLOW_IPS` with only
the actual trusted proxy addresses, and ensure external callers cannot reach the
API directly or forge forwarded headers. Do not trust `*`. Otherwise the limiter
uses the proxy peer's IP and its quota is shared. API_INTERNAL_URL health/session
calls must send an allowed Host. API HSTS is conditional on trusted HTTPS scheme;
frontend HSTS belongs to the TLS edge.

API docs are disabled by default in production. Set `API_DOCS_ENABLED=true` only
when deliberately exposing them. Configure an edge body-size limit near
`MAX_DATASET_UPLOAD_MB` (plus small multipart overhead), request timeouts, and edge
rate limits. The application SQLite limiter is atomic across local API processes,
persists in the artifact volume, and supports **one host on a local filesystem**.
Replicas across hosts require a shared/distributed limiter. It is not a replacement
for an internet-facing edge rate policy. Backups must cover Postgres and artifacts;
restrict volume access and retain logs without secrets.

## Verification

Through the served frontend, verify public Home/Sign In/Register; signed-out
account/projects/new/deep project/research redirects; safe return after login;
authenticated home/navigation; logout then Back/revisit; and session expiration.
Create users A/B, create an A project, and verify B receives 404 for its frontend
URL and direct API URL. Run the API cross-user/security suites too.

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/web_tests -q
PYTHONPATH=. .venv/bin/python -m pytest tests --ignore=tests/web_tests -q
.venv/bin/python -m compileall backend scripts
.venv/bin/python -m alembic check
cd frontend
npm run lint
npm run build -- --webpack
node tests/auth-navigation.test.mjs
```

Also run `git diff --check` from the repository root. Passing a build does not
replace runtime authentication checks. See [SECURITY.md](SECURITY.md) for CSRF,
JWT revocation, CSP, single-host limiting, and multipart-spooling limitations.

For the optional browser matrix, install Playwright in a temporary tooling
location, install Chromium, and run against disposable development services:

```bash
npm install --prefix /tmp/evomind-browser --no-save playwright
PLAYWRIGHT_BROWSERS_PATH=/tmp/evomind-browser/browsers /tmp/evomind-browser/node_modules/.bin/playwright install chromium
PLAYWRIGHT_BROWSERS_PATH=/tmp/evomind-browser/browsers PLAYWRIGHT_MODULE=/tmp/evomind-browser/node_modules/playwright/index.mjs node frontend/tests/security-browser.mjs
```

`SMOKE_FRONTEND_URL` and `SMOKE_API_URL` override localhost:3000/8000. The matrix
creates two fixture accounts and cleans up its project; use a disposable database
or remove only the fixture accounts recorded by `SMOKE_FIXTURE_RECORD`. No browser
library is added to the production application dependencies.
