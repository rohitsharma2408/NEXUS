# NEXUS 2.0 hardening review

This document records a repository-backed first-pass review and distinguishes fixes already applied on
this branch from launch blockers that require a deliberate architecture decision and broader tests.

## Changes applied on this branch

1. **PostgreSQL default credential removed.** Docker Compose now requires POSTGRES_PASSWORD instead
   of silently falling back to the public example value change_me.
2. **PostgreSQL host binding restricted to localhost.** The development port is bound to
   127.0.0.1 rather than every host interface.
3. **API exception disclosure reduced.** /investigate now logs the traceback server-side and returns
   a generic error to clients rather than exposing raw exception text.
4. **Request input bounded.** The question field is limited to 8,000 characters.
5. **Liveness endpoint labelled accurately.** /health reports a liveness check; it does not claim that
   PostgreSQL, LLM providers, Redis or workers are ready.

## Required local setup change

Add a strong, unique POSTGRES_PASSWORD to the local .env file before running Docker Compose.
Do not commit .env or real credentials. Existing persisted PostgreSQL volumes are not automatically
reconfigured when POSTGRES_PASSWORD changes; rotate the database role password explicitly if a
volume was already initialised with the old value.

## Confirmed gaps that remain open

These are not represented as fixed:

- **API authentication:** /investigate currently has no end-user authentication. x_actor is caller-
  supplied metadata, not identity proof. Do not expose this API publicly until authentication and
  authorization are implemented and tested.
- **Tenant isolation:** no verified end-to-end user/tenant ownership enforcement was found in the
  reviewed API entry point. Dataset, project, model, document, job and audit access must be scoped
  to an authenticated tenant.
- **Owner/developer console:** audit endpoints use a single AUDIT_ADMIN_TOKEN, not a complete
  owner/developer RBAC system. Keep them private until replaced with authenticated role checks.
- **Secrets management:** environment variables are currently used. Production deployment needs a
  managed secret store or KMS-backed envelope encryption, rotation and redaction.
- **Readiness and dependency health:** add separate readiness checks for database, vector store,
  cache, object storage, LLM provider configuration and worker availability. Avoid making a health
  endpoint perform expensive checks on every probe.
- **Centralised observability:** aggregate structured logs, metrics and distributed traces; propagate
  request/trace IDs across API, agents and workers; redact credentials and sensitive user data.
- **Background processing:** long-running ingestion, profiling, model training and report generation
  should run in durable background jobs with persisted state, idempotency, cancellation, retries and
  resource limits. Redis must not be the sole source of truth for durable job state.
- **Resource safety:** add database connection pool limits, upload limits, per-user concurrency quotas,
  worker memory/CPU limits, query timeouts and disk-space alerts.
- **Backup and recovery:** automate encrypted backups and periodically test restoration.
- **Deployment safety:** add migrations, CI tests, dependency/image scanning, health-gated deployment
  and rollback procedures.

## Supervisor observations requiring a separate tested change

The reviewed supervisor currently defaults needs_sql to true and its classification fallback also
requests SQL. The drill-down step is called for every investigation; its internal parser may return
None, but it can still open a database connection to determine the latest month. The LangGraph graph
also fans out to SQL, ML, RAG and drill-down branches unconditionally. Change this only with tests
covering ordinary questions, SQL-only questions, ML questions, document questions, period-change
questions, classifier failures and both sequential and LangGraph execution modes.

## Production launch gates

Do not call the platform production-ready until all of the following pass:

- Unauthenticated requests are rejected on every protected endpoint.
- Cross-tenant access tests prove users cannot read or mutate another tenant's resources.
- Secret scanning confirms no credentials appear in responses, logs, traces or committed files.
- Dependency outage tests cover database, cache, worker, object storage and model providers.
- Large-file tests demonstrate bounded memory use and resumable ingestion.
- Backup restoration is demonstrated, not merely scheduled.
- CI runs unit, integration, security and regression tests before deployment.
