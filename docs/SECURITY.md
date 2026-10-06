# EvoMind Security

## Authentication

EvoMind uses JWT authentication through HttpOnly cookies.

Passwords are hashed using the configured password hashing implementation and are never stored in plaintext.

Authentication endpoints use cache-control protection, and unknown-email login attempts perform dummy password verification to reduce account-enumeration timing differences.

## HTTP Security Headers

The FastAPI application applies security headers including:

- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: no-referrer`
- a restrictive `Permissions-Policy`

HSTS is not enabled by the application because TLS termination is deployment-specific.

A production reverse proxy should provide HTTPS and appropriate transport-security policy.

## CORS

CORS is restricted to the configured frontend origin.

Credentials are allowed because authentication uses HttpOnly cookies.

Production deployments must use an explicit HTTPS frontend origin.

## Environment Security

Secrets must be provided through environment variables.

Never commit:

- `.env`
- `.env.docker`
- database passwords
- JWT secrets
- API keys
- access tokens
- provider credentials

Only example environment files containing non-secret placeholders belong in Git.

## Production Configuration

When `APP_ENVIRONMENT=production`, EvoMind rejects unsafe configuration such as:

- short or placeholder JWT secrets
- insecure authentication cookies
- non-HTTPS frontend origins

Production deployments must use:

- a strong randomly generated JWT secret
- HTTPS
- `COOKIE_SECURE=true`
- explicit production database credentials
- controlled network exposure

## Authorization

Project-scoped resources are resolved through the authenticated project owner.

Resources owned by another user should normally appear as not found rather than exposing their existence.

## Dataset Security

Uploaded datasets are validated and stored using server-controlled paths.

The application enforces upload-size limits and does not trust user-supplied filesystem paths.

## Worker Security

Workers execute only validated EvoMind experiment and evolution configurations.

LLM output does not receive arbitrary shell or Python execution capability.

Job execution uses bounded attempts and stale-job recovery.

## Known Deployment Boundaries

The Docker Compose configuration is primarily a reproducible local and demonstration environment.

Internet-facing production deployment additionally requires:

- TLS termination
- production secret management
- database backup policy
- infrastructure-level network restrictions
- monitoring and log retention
- reverse-proxy configuration

Rate limiting is not currently provided by the application and should be added at the deployment edge if required.
