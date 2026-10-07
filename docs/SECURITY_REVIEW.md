# Authentication and Deployment Security Review

Reviewed on 2026-10-07, branch `feature/web-systems-foundation`.
Application hardening is implemented and verified. Docker deployment sign-off
remains incomplete because the host account cannot access the Docker socket and
passwordless sudo is unavailable. No commits were created.

## Initial audit and severity

No confirmed critical backend authorization flaw was found. Existing private API
routers independently authenticated users and checked project ownership.

- **High:** no common frontend route/session boundary; explicit mutation-origin
  validation was missing for cookie authentication.
- **Medium:** no login/register throttling or trusted-host enforcement; production
  API documentation was enabled; private caching and centralized 401 behavior
  were inconsistent; raw worker/internal error strings could reach API consumers;
  default validation responses could echo submitted password values. The Docker
  development JWT placeholder was not rejected by the original production check.
- **Low:** signed-out homepage displayed private navigation and Create Project;
  Sign In lacked accessible labels/autocomplete and registration links; logout
  returned to Sign In rather than public Home; dead navigation placeholders existed.

Original frontend changes existed before this task in Home, Projects, New Project,
project detail, dataset listing, StatusBadge, WorkflowHeader, and `lib/ui.tsx`.
They were preserved. StatusBadge and `lib/ui.tsx` were not edited by this task.
No research-owned code or contracts were changed.

## Final authentication architecture

Public routes: `/`, `/login`, `/register`.

Private routes: `/account`, `/projects`, `/projects/new`, `/projects/**`,
`/research/llm-guidance-study`, and other/future application page paths.
Framework static assets and the favicon are excluded from the page gate. There
are no frontend API handlers; any added later need independent authorization.

1. Next.js 16 `proxy.ts` redirects missing sessions and verifies present cookies
   with FastAPI `/auth/me`. A forged cookie is insufficient.
2. Project paths receive an owner-scoped lookup before streaming. A foreign
   project returns actual HTTP 404, not a streamed 200 “not found” page.
3. The client application boundary verifies once per navigation before mounting
   private components, including cached client navigation. Account and application
   navigation share its returned user object, never a token.
4. Every private API independently verifies JWT/user identity and ownership.
5. Private API 401 responses discard client state and navigate to Sign In with
   a calm expiry notice and centrally validated internal `next`.
6. Registration retains register → Sign In → Projects/validated return path.
   Logout deletes the matching cookie and navigates to Home. Restored private
   browser-history documents reload; same-origin tabs receive logout/expiry events.

Automatic application-link prefetch is disabled to avoid auth requests for every
visible link. An ordinary private request makes two session checks (server gate
and client boundary), with an additional project owner lookup for project paths.
A client-cached navigation performs the client check. There is no polling.

## API authorization and evidence review

Automated exhaustive tests cover **31 private API operations** returning 401
without a session and **18 foreign-project GET operations** returning 404.
Existing suites additionally cover cross-user/cross-project datasets, experiment
results, evolution runs, observability, registered-model reads/retirement/
registration, and report exports. Child identities are scoped to the authorized
project and applicable dataset/version. Request ownership is assigned server-side.

Root/health and register/login/logout are intentionally public API entry points;
`/auth/me` and application/research APIs are protected. The research study is
shared among authenticated users. SQL is parameterized. Research configurations
remain schema/allowlist/resource bounded. No arbitrary code/model upload endpoint
was introduced. CSV storage uses generated UUID paths, size/content checks,
SHA-256, cleanup on failure, and sanitized display filenames. Report exports and
observability use established allowlisted projections.

Cookies remain HttpOnly, host-only, Path=/, SameSite=Lax, and Secure in production.
JWT verification permits HS256 only, requires subject/issued-at/expiry, verifies
signature/time/UUID, and resolves an existing user. Argon2 and 8–128 character
password bounds are preserved. Unknown-email dummy verification and generic
login failures remain. Tokens never enter JavaScript storage/public variables.

Unsafe requests check exact Origin, with Referer-origin fallback; production
rejects absent origins. SameSite=Lax complements that check. CORS permits only the
configured origin, required methods, and Content-Type. Trusted hosts are explicit.
Auth/private responses are no-store. Validation omits submitted input; HTTP 500s
and serialized worker errors are safe; exception logs contain only diagnostic
types rather than raw traceback/SQL parameters.

Both layers provide nosniff, DENY framing, no-referrer, Permissions-Policy, and a
baseline CSP. API HSTS is HTTPS/production conditional; frontend HSTS belongs to
the TLS edge. Production rejects insecure cookies/HTTP origins, development JWT
placeholders, default test hosts, and placeholder DB credentials. Docs default off.

Login/register limits default to 10/5 attempts per peer IP per 60-second fixed
window. Persistent SQLite transactions coordinate local processes; failures close
with 503 and limits return 429/Retry-After. Four-process stress admitted exactly
5 of 30 attempts against a configured five-attempt quota. This is not distributed
rate limiting and requires a local filesystem/shared host volume.

## Verification results

- Final complete web suite: **446 passed**, 7 deprecation warnings.
- Research suite: **1,106 passed, 957 subtests passed**.
- Final focused security suite before the complete rerun: **148 passed**.
- Return-path unit checks: **17 passed**.
- Chromium browser matrix: **21 passed**, using isolated local API/frontend ports
  8300/3300 and real PostgreSQL. It covers public/private routes, forged cookies,
  registration/keyboard login, safe return URLs, signed-in Home, HttpOnly cookies,
  project creation, foreign-project frontend/API 404s, logout/Back, cross-tab
  logout, API 401 expiry UX, client-cached navigation, and one client session check
  per private navigation. Temporary project/accounts were removed.
- Frontend lint and normal `npm run build -- --webpack`: passed.
- `python -m compileall backend scripts`: passed using the project venv.
- `python -m alembic check`: no new upgrade operations.
- Development and production Compose configuration: passed.
- `git diff --check`: passed.
- Git secret checks: only three example env files are tracked; no private-key,
  provider-key, or AWS access-key pattern candidates were found. Runtime env files
  are ignored by Git/Docker; no frontend JWT storage/signing-secret exposure found.
- Frozen research directories/contracts: unchanged.
- Docker image build/start/health/migration/workers: **not verified**. Build and
  runtime attempts failed on `/var/run/docker.sock` permissions; sudo requires an
  unavailable password. Non-root users/volume configuration were verified in
  Dockerfile/Compose source, not in running containers.

The installed Next.js proxy/authentication guides were inspected. A stale generated
development route-type file was backed up to `/tmp` and regenerated; no source
work was removed. The final production build uses the project's usual API config,
not the temporary smoke URL. The isolated test servers were stopped.

## Remaining limitations

- Docker runtime sign-off and real TLS-edge deployment checks remain outstanding.
- Stateless logout removes the cookie but does not revoke stolen JWTs before expiry.
- CSP is a compatible baseline, not nonce-based script/XSS protection.
- The limiter supports one host/local filesystem. Multiple hosts need edge/shared
  limiting; fixed-window bursts and shared-NAT/proxy quotas remain possible.
- Host-only cookies require a common frontend/API hostname or deliberate proxy
  architecture. The TLS edge must enforce HTTPS/HSTS, body-size/time limits, and
  safe forwarded-header handling. These are documented, not deployed here.
- Multipart parsing can spool before the storage size bound; enforce edge limits.
- Registration 409 still signals an existing account, despite generic wording.
  Login public errors/timing paths do not distinguish unknown vs wrong credentials.
- No issuer/audience/revocation infrastructure was introduced.

## Files and final Git status

The status below includes preserved original user work. The task-specific changes
cover backend HTTP/auth/config/error boundaries, CSV filename metadata, frontend
session/navigation/auth UX and API fetching, production Compose, documentation,
and security tests. `frontend/components/status-badge.tsx` and
`frontend/lib/ui.tsx` remain pre-existing changes untouched by this task.

```text
 M .env.docker.example
 M .env.example
 M backend/api/routes/auth.py
 M backend/api/routes/evolution.py
 M backend/api/routes/experiments.py
 M backend/api/routes/model_registry.py
 M backend/api/routes/research.py
 M backend/core/config.py
 M backend/core/http_security.py
 M backend/main.py
 M backend/schemas/evolution.py
 M backend/schemas/experiment.py
 M backend/services/dataset_storage.py
 M docker-compose.yml
 M docs/API_CONTRACT.md
 M docs/ARCHITECTURE.md
 M docs/DEPLOYMENT.md
 M docs/SECURITY.md
 M frontend/.env.example
 M frontend/app/account/page.tsx
 M frontend/app/layout.tsx
 M frontend/app/login/page.tsx
 M frontend/app/page.tsx
 M frontend/app/projects/[id]/datasets/[datasetId]/analysis/page.tsx
 M frontend/app/projects/[id]/datasets/[datasetId]/configure/page.tsx
 M frontend/app/projects/[id]/datasets/[datasetId]/page.tsx
 M frontend/app/projects/[id]/datasets/page.tsx
 M frontend/app/projects/[id]/evolution/[evolutionRunId]/page.tsx
 M frontend/app/projects/[id]/evolution/page.tsx
 M frontend/app/projects/[id]/experiments/[experimentId]/page.tsx
 M frontend/app/projects/[id]/models/page.tsx
 M frontend/app/projects/[id]/page.tsx
 M frontend/app/projects/new/page.tsx
 M frontend/app/projects/page.tsx
 M frontend/app/register/page.tsx
 M frontend/app/research/llm-guidance-study/page.tsx
 M frontend/components/app-sidebar.tsx
 M frontend/components/evolution-model-registry.tsx
 M frontend/components/primary-button.tsx
 M frontend/components/project-dashboard.tsx
 M frontend/components/registered-model.tsx
 M frontend/components/status-badge.tsx
 M frontend/components/workflow-header.tsx
 M frontend/lib/api.ts
 M frontend/next.config.ts
 M frontend/package.json
 M tests/web_tests/conftest.py
 M tests/web_tests/test_agent_observability_api.py
 M tests/web_tests/test_config_security.py
 M tests/web_tests/test_cors_security.py
 M tests/web_tests/test_evolution_api.py
?? backend/core/auth_rate_limit.py
?? docker-compose.production.yml
?? docs/SECURITY_REVIEW.md
?? frontend/app/error.tsx
?? frontend/app/not-found.tsx
?? frontend/components/app-link.tsx
?? frontend/components/auth-boundary.tsx
?? frontend/components/auth-form.tsx
?? frontend/components/session-lifecycle.tsx
?? frontend/lib/auth-navigation.ts
?? frontend/lib/http.ts
?? frontend/lib/session-events.ts
?? frontend/lib/session.ts
?? frontend/lib/ui.tsx
?? frontend/proxy.ts
?? frontend/tests/auth-navigation.test.mjs
?? frontend/tests/security-browser.mjs
?? tests/web_tests/test_auth_boundary.py
```
