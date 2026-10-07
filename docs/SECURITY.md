# EvoMind Security

## Public product and authenticated application

Public frontend pages are `/`, `/login`, and `/register`. All other page paths
are private, including `/account`, `/projects`, `/projects/new`, every project
subpage, and `/research/llm-guidance-study`. Next static framework assets and the
favicon are excluded from the page gate. Do not add private frontend API handlers
without independent authorization; there are currently no frontend API handlers.

Next.js 16 `frontend/proxy.ts` checks private requests before rendering. Missing
cookies redirect immediately; present cookies are verified by FastAPI `/auth/me`
with a five-second timeout and no caching. Invalid, expired, or deleted-user
sessions redirect to Sign In with a safe internal return path. Backend outages
fail closed with 503. This deliberately uses authoritative backend verification
rather than sharing a JWT key with Next or trusting cookie presence. The gate also
checks project ownership before allowing project subpages, returning a real HTTP
404 before Next begins streaming. Client-cached navigations retain the client
authentication boundary and independent owner-scoped API authorization.

The homepage derives session information on the server. Signed-out visitors see
Sign In and Start for Free (`/register`); signed-in visitors see application
navigation and Create Project. Registration preserves the existing flow:
register → Sign In → `/projects` or validated `next`. Already signed-in visitors
to auth forms return to the application. The shared return-path utility rejects
external URLs, protocol-relative paths, backslashes, control characters, malformed
escapes, and auth-form loops.

A client boundary also verifies `/auth/me` once per private navigation before
mounting private components. This covers prefetched/client-cached pages that do
not make a fresh proxy request. The account/header consume that same user context.
Application links disable automatic prefetch so a screen full of private links
does not trigger a session lookup for each link. An ordinary uncached navigation
therefore makes two session verifications (proxy
and client boundary); cached client navigation makes one. There is no auth polling.

Private browser API calls use one fetch wrapper. A 401 performs a full navigation
to Sign In, discarding React state and the Next client router cache, with a concise
session-expired notice. Logout checks the response, clears the matching cookie,
and performs a full navigation to `/`. A page lifecycle hook conceals private
pages when leaving and reloads restored back/forward-cache documents before
showing their contents. BroadcastChannel communicates logout/expiry events (no
tokens or user data) to other same-origin tabs so their UI refreshes too. There
is no continuous session polling.

## Authoritative API authorization

Root and health endpoints are public. Registration, login, and logout are public
entry points; `/auth/me` requires authentication. Every projects/datasets/version/
analysis/configuration/experiment/result/evolution/job/progress/observability/
model-registry/report/export and private research-study operation independently
requires `get_current_user`. Owner queries bind project ID to the authenticated
user ID. Child queries bind child IDs to that authorized project and, when needed,
the dataset/version. Cross-user resources return 404. The research study is
intentionally shared among authenticated users, independent of project ownership.

SQLAlchemy uses parameterized queries. API requests cannot set ownership, worker
IDs, internal paths, or server timestamps; these are assigned by the server.
Research submissions pass schema validation and bounded resource/algorithm
policies. No public arbitrary Python/shell execution or model-artifact upload is
provided. Model registry reads trusted server evidence, not uploaded pickle files.
Reporting exports use owner authorization, allowlisted fields, and generated safe
filenames. Observability exposes persisted structured evidence, not hidden reasoning.

## Cookies, JWTs, and passwords

The host-only authentication cookie is HttpOnly, Path=/, SameSite=Lax, with Secure
required in production. Delete uses the same cookie properties. JWTs never enter
localStorage, sessionStorage, browser-accessible state, query strings, or public
environment variables. Signing/verifying uses HS256 only, verified signatures,
required `sub`, `iat`, and `exp`, expiry/issued-at validation, a UUID subject, and
an existing-user lookup. No issuer/audience is currently configured.

Passwords use Argon2 through pwdlib, with 8–128 character input bounds. Unknown
emails perform dummy hash verification; login errors are generic. Registration
conflicts use a generic message but still return 409; registration status therefore
remains an account-existence signal. Validation responses omit submitted values
so passwords are not echoed. Hashes are excluded by response schemas.

Logout removes the browser cookie. Stateless JWTs are not revoked server-side;
a previously stolen token remains usable until its expiry. Choose a suitable
`ACCESS_TOKEN_EXPIRE_MINUTES`, protect TLS and hosts, and rotate the signing key
if necessary. Revocation infrastructure is outside this milestone.

## CSRF and CORS

All unsafe methods (POST/PATCH/PUT/DELETE) validate Origin against exactly
`FRONTEND_ORIGIN`, including login/register/logout. Referer origin is a fallback
when Origin is absent. Foreign and `null` origins are rejected. Production rejects
unsafe requests with neither Origin nor Referer. Originless local scripts work
outside production unless Fetch Metadata explicitly reports cross-site access.
Production automation must supply the trusted Origin. No mutation uses GET.
SameSite=Lax and this explicit origin boundary protect first-party cookie requests;
CORS alone is not the defense. This architecture requires frontend and API on the
same site, preferably the same hostname. Unrelated domains need a different cookie/
CSRF design and are not supported by simply changing SameSite.

CORS grants credentialed access only to the configured origin, with GET, POST,
PATCH, DELETE, OPTIONS and the Content-Type header. OPTIONS remains
available. No wildcard or arbitrary reflected origin is used.

## Rate limiting

Login permits 10 attempts and registration 5 attempts per peer IP per fixed
60-second window by default. `AUTH_LOGIN_LIMIT`, `AUTH_REGISTER_LIMIT`, and
`AUTH_RATE_WINDOW_SECONDS` configure these values. All attempts, including malformed
requests, count. 429 returns Retry-After; an unavailable limiter fails closed with
503. SQLite transactions atomically coordinate processes using
`AUTH_RATE_LIMIT_PATH` (default `artifacts/security/auth-limits.sqlite3`). The Docker
artifact volume preserves counters across process restarts. Stored peer keys are
hashed and expired windows are deleted on access.

This is a **single-host local-filesystem limiter**, not a distributed service.
Do not put its SQLite file on an unreliable network filesystem. Multiple hosts
need a shared edge/distributed limiter. The application uses the connection peer,
not untrusted Forwarded/X-Forwarded-For values. Behind a reverse proxy, configure
proxy trust explicitly (see deployment); otherwise clients share a conservative
proxy-IP quota. Fixed windows permit a burst at the window boundary. Shared NATs
can also share a quota; edge limits remain advisable for public deployment.

## Headers, caching, and errors

API and frontend set nosniff, DENY framing, no-referrer and a restrictive
Permissions-Policy. CSP restricts frame ancestors, objects, base URI, and form
destinations without breaking Next inline bootstrapping. This is a baseline CSP,
not a complete script/XSS defense: nonce-based script restrictions remain work.
API HSTS is emitted only for production requests actually marked HTTPS. The TLS
edge must supply HSTS for the frontend and securely forward scheme information.

Auth and private API responses use no-store, including handled failures. Next page
responses are private/no-store; static framework assets retain normal caching.
Unhandled exceptions return generic 500 responses. The HTTP boundary catches
these before the server emits tracebacks and logs only the exception type,
preventing raw SQL parameters or submitted values from entering error logs. Stored worker error strings
are sanitized at response serialization, preserving internal evidence. Expected
validation/not-found errors use controlled messages. Avoid placing secrets in
worker logs, research records, or user-editable configuration.

## Uploads and deployment configuration

CSV uploads are size bounded, content validated, SHA-256 hashed, and written only
to UUID-generated paths. Submitted filenames are display metadata with path and
control-character sanitization. Failures clean up partial files. MIME type alone
is not trusted; uploaded content is never executed. The size bound applies to the
streamed storage step; a reverse-proxy body limit is also required because multipart
parsing may spool the request before that step.

Production fails startup for short/placeholder/development JWT keys, insecure
cookies, HTTP frontend origins, default test trusted hosts, wildcard/invalid hosts,
and placeholder database credentials. `TRUSTED_HOSTS` is a JSON list of explicit
API hostnames, including necessary internal healthcheck names. API docs/OpenAPI
are disabled by default in production; `API_DOCS_ENABLED=true` deliberately enables
them. Development allows localhost HTTP and docs.

Only public API base URLs belong in NEXT_PUBLIC variables. Real environment files
are ignored by Git and Docker; tracked examples contain placeholders/development
values. Backend and frontend images run as non-root. Production requires TLS,
strong database credentials, network isolation, backups, log management, and
an appropriate edge rate/body-limit policy. See [DEPLOYMENT.md](DEPLOYMENT.md).
