# EvoMind Web/System refactoring report

## 1. Executive summary

Shared responsibilities now have canonical implementations without changing
route contracts, database schemas, research algorithms, authentication policy,
or approved presentation. Existing user edits were retained. No dependencies,
migrations or commits were added. All work is left unstaged for review.

## 2. Duplication audit and final dispositions

Original inventory and risks: [duplication-audit.md](duplication-audit.md).

| ID | Type | Original locations | Canonical implementation | Action | Status |
| --- | --- | --- | --- | --- | --- |
| 001 | ownership/security | seven project route modules | api/dependencies.require_owned_project | merge 20 implementations used by 28 handlers | RESOLVED |
| 002 | database | experiments, research_configurations, SQL resolver | services/datasets.get_dataset_version_for_project | merge query | RESOLVED |
| 003 | database | evolution_runs, evolution_jobs | evolution_jobs.get_job_for_evolution_run | reuse existing callable; retain used import alias | RESOLVED |
| 004 | loading/icon | project new/detail, datasets | components/spinner.tsx | extract identical SVG | RESOLVED |
| 005 | formatting | dataset list/detail | lib/format.formatBytes | extract identical function | RESOLVED |
| 006 | formatting | evolution-view, dashboard and evidence callers | lib/format.formatMetric | centralize precision, explicit missing text | RESOLVED |
| 007 | errors | new project, lib/ui | lib/errors.getErrorMessage | merge and move out of styles | RESOLVED |
| 008 | HTTP | evolution/report JSON parsing | lib/http.parseJsonResponse | centralize tolerant parsing and domain error construction | RESOLVED |
| 009 | alerts | models, study, dashboard export | components/error-state.tsx | extract identical alert surface | RESOLVED |
| 010 | evidence UI | evolution-view and cross-domain consumers | components/evidence-fields.tsx | move shared presentation out of evolution | RESOLVED |
| 011 | form styling | new project's fieldBase, lib/ui | lib/ui.fieldClass | reuse existing classes | RESOLVED |
| 012 | auth/dead branches | client page/component 401 branches | lib/http.apiFetch | delete unreachable redirects/router imports | RESOLVED |
| 013 | worker state | jobs/evolution_jobs and workers | existing domain services | preserve differing transactions/recovery | INTENTIONALLY SEPARATE |
| 014 | workflow | header, new project progress, old stepper | live header and setup progress | preserve designs; delete unused old stepper under 019 | INTENTIONALLY SEPARATE |
| 015 | dates | project relative dates, dashboard dates, timestamps | lib/format.formatDateTime for identical timestamps | merge 10 occurrences; retain different policies | RESOLVED / INTENTIONALLY SEPARATE |
| 016 | test setup | repeated login, pipeline and cleanup factories | existing web tests | retain readable scenario setup | INTENTIONALLY SEPARATE |
| 017 | status | domain status displays | existing components/status-badge.tsx | verify canonical badge; retain result-panel semantics | RESOLVED (already shared) |
| 018 | navigation/layout | public header, projects header, workflow layout | existing live layouts | preserve public/private and width differences; delete unused sidebar under 019 | INTENTIONALLY SEPARATE |
| 019 | dead modules | AppSidebar, WorkflowStepper, Panel | none | confirm static/dynamic/framework usage, delete | RESOLVED |
| 020 | scoped resource queries | experiments, research_configurations, SQL resolver | services/research_resources.py and services/datasets.py | merge pipeline/protocol/configuration/dataset reads | RESOLVED |
| 021 | HTTP policy differences | registry/study vs evolution/report | existing domain API functions | preserve JSON rejection/tolerance and error copy | INTENTIONALLY SEPARATE |
| 022 | React state/loading | lists, analysis, registry, experiment/evolution polling | existing domain coordinators | preserve cancellation, retries and terminal semantics | INTENTIONALLY SEPARATE |

## 3. Shared frontend components

| Component | Location | Responsibility | Used by |
| --- | --- | --- | --- |
| Spinner | frontend/components/spinner.tsx | existing decorative busy SVG | project create/detail, datasets upload |
| ErrorState | frontend/components/error-state.tsx | exact alert paragraph and shared surface | models page, study page, dashboard export |
| Fields | frontend/components/evidence-fields.tsx | semantic evidence definition list | evolution view/detail, model evidence, agent activity, study |

These components remain server-compatible and preserve semantic HTML, ARIA,
class names and labels. Existing StatusBadge, MetricCard, PrimaryButton,
WorkflowHeader and auth components remain canonical. No second design system.

## 4. Shared hooks and utilities

- `lib/format.ts`: bytes, four-decimal metrics, ordinary locale timestamps,
  evidence-value rendering. Missing metric text remains explicit per caller.
- `lib/errors.ts`: string/FastAPI-array detail extraction, relocated from styling.
- `lib/evolution.ts`: existing shared stop-reason labels moved to a domain utility.
- `lib/http.ts`: shared tolerant JSON response parser; domain error classes and
  fallback messages remain unchanged. Existing apiFetch still owns credentials,
  caching, session broadcasts and full expiry navigation.
- No custom hook added: similar effects have materially different responsibilities.

## 5. Backend refactoring

`require_owned_project` uses the existing ownership-aware service query and
returns the Project or the same 404. Explicit detail overrides preserve the
period used by reporting/registry routes. The existing user/database dependencies
and order of resource validation remain unchanged.

Dataset-version lookup joins Dataset before filtering project ownership. New
`research_resources.py` owns pipeline, evaluation and ML configuration reads,
with every original project/dataset filter retained. SQLExperimentResolver keeps
UUID validation, experiment/version binding and research input translation.
These query functions only read; commit, rollback, locks and job state transitions
remain with existing services. The used evolution-job import alias preserves its
existing callable name without another implementation.

## 6. Dead code removed

Deleted unused AppSidebar, WorkflowStepper and Panel modules. Searches covered
imports, re-exports, JSX names and dynamic loading in frontend/tests/scripts;
these files are outside framework entry-point locations. Removed duplicate
spinner/formatter/parser/query bodies, local browser 401 branches that apiFetch
cannot return, obsolete router dependencies and unused Python/TypeScript imports.
Public SVG assets remain because they are URL-addressable resources.

## 7. Intentional duplication

Validation and final-test labels/data remain explicit and independent. Ordinary
search and research-study evidence remain separate. Worker timestamps, transaction
recovery, last_error propagation and stale defaults differ. Project relative dates
and dashboard date options differ from ordinary timestamps. Public/private
navigation and workflow layouts have different presentation responsibilities.
Raw XHR progress upload retains its own 401 policy; server session verification
retains server-specific token forwarding and returns null on unauthenticated users.
Registry/study malformed-success JSON rejects while evolution/report tolerates it.
Test fixture copies remain readable and isolated; their reduction is optional debt.

## 8. Architectural improvements

Cross-domain evidence consumers no longer depend on evolution presentation.
Pure formatting and error functions live in libraries. Ownership HTTP policy
lives at the API boundary. Resource reads live in focused services rather than
integration copies. No giant utility, generic data grid, global state, context,
barrel files or new client boundaries were introduced.

## 9. Security impact

Authentication, authorization and security semantics are unchanged. Foreign
projects still receive 404; owner IDs come from get_current_user. JWT/cookie,
CSRF/origin, rate limits, headers and production configuration were not changed.
Frontend expiry still broadcasts, preserves the safe return path and performs a
full navigation. Added HTTP regressions cover this policy and safe error fallback.

## 10. Research integrity

No files changed in backend/{agents,ai,data,evaluation,evolution,experiments,memory,ml}
or contracts. The protected exact-body audit found no identical nontrivial function
bodies of at least eight lines. Research-owned structural validation/storage
patterns remain frozen. Validation/final-test data sources were not merged.

## 11. Before/after

| Responsibility | Before | After |
| --- | --- | --- |
| project route ownership guard | 20 independent implementations | 1 guard serving 28 handlers |
| busy spinner | 3 copies | 1 component, 3 consumers |
| byte formatting | 2 functions | 1 function |
| four-decimal metric formatting | 2 independently maintained functions | 1 function with explicit fallback |
| ordinary timestamp rendering | 10 expressions in domain UI | 1 formatter |
| error detail parsing | 2 functions | 1 library function |
| tolerant HTTP JSON parsing | 3 copies | 1 parser |
| identical alert surface | 3 JSX copies | 1 component |
| dataset version project lookup | 3 queries | 1 service query |
| pipeline/protocol/configuration lookup | 2 queries per resource | 1 query per resource |
| evolution job lookup | 2 functions | 1 function |
| unused UI modules | 3 | 0 |
| status badge | 1 existing shared component | 1 retained shared component |

## 12. Validation

| Check | Result |
| --- | --- |
| `npm run lint` (frontend) | pass, 0 errors, 0 warnings |
| `npm run build -- --webpack` (frontend) | pass, TypeScript and all application route entries built |
| `PYTHONPATH=. pytest tests/web_tests -q` | 446 passed, 7 warnings in 210.72s (0:03:30) |
| affected resolver/submission/real-execution subset | 36 passed, 6 existing deprecation warnings |
| `PYTHONPATH=. pytest tests --ignore=tests/web_tests -q` | 1106 passed, 957 subtests passed in 374.99 seconds |
| `node frontend/tests/auth-navigation.test.mjs` | 17 passed, 0 failed |
| `node frontend/tests/http-response.test.mjs` | 8 passed, 0 failed |
| `python -m compileall backend scripts` | pass |
| `python -m alembic check` | pass; no new upgrade operations |
| `git diff --check` | pass |

The first sandboxed build could not spawn TypeScript correctly, and the
sandboxed database check could not connect. The same required checks passed with
approved execution access; no project configuration was changed to bypass them.
The complete web suite was rerun after the final integration extraction.

Route-decorator AST comparison confirms existing API paths, response models and
status contracts. Spinner comparison confirms identical SVG/ARIA markup at all
three original locations. Import scans confirm canonical definitions and no stale
Fields/score imports or deleted-component callers. Full browser/screenshot testing
was not run: Playwright is not installed in the available environment. Identical
markup/styles and production compilation support presentation preservation, but
pixel-level visual regression is not claimed.

## 13–15. File inventory

### Added

- `backend/services/research_resources.py`
- `docs/refactoring/duplication-audit.md`
- `docs/refactoring/refactoring-report.md`
- `frontend/components/error-state.tsx`
- `frontend/components/evidence-fields.tsx`
- `frontend/components/spinner.tsx`
- `frontend/lib/errors.ts`
- `frontend/lib/evolution.ts`
- `frontend/lib/format.ts`
- `frontend/tests/http-response.test.mjs`

### Modified

- `backend/api/dependencies.py`
- `backend/api/routes/datasets.py`
- `backend/api/routes/evolution.py`
- `backend/api/routes/experiments.py`
- `backend/api/routes/model_registry.py`
- `backend/api/routes/projects.py`
- `backend/api/routes/reporting.py`
- `backend/api/routes/research_configurations.py`
- `backend/integrations/sql_experiment_resolver.py`
- `backend/services/datasets.py`
- `backend/services/evolution_runs.py`
- `backend/services/experiments.py`
- `backend/services/research_configurations.py`
- `frontend/app/page.tsx`
- `frontend/app/projects/[id]/datasets/[datasetId]/analysis/page.tsx`
- `frontend/app/projects/[id]/datasets/[datasetId]/configure/page.tsx`
- `frontend/app/projects/[id]/datasets/[datasetId]/page.tsx`
- `frontend/app/projects/[id]/datasets/page.tsx`
- `frontend/app/projects/[id]/evolution/[evolutionRunId]/page.tsx`
- `frontend/app/projects/[id]/evolution/page.tsx`
- `frontend/app/projects/[id]/experiments/[experimentId]/page.tsx`
- `frontend/app/projects/[id]/models/page.tsx`
- `frontend/app/projects/[id]/page.tsx`
- `frontend/app/projects/new/page.tsx`
- `frontend/app/projects/page.tsx`
- `frontend/app/research/llm-guidance-study/page.tsx`
- `frontend/components/agent-activity.tsx`
- `frontend/components/evolution-model-registry.tsx`
- `frontend/components/evolution-view.tsx`
- `frontend/components/project-dashboard.tsx`
- `frontend/components/registered-model.tsx`
- `frontend/lib/api.ts`
- `frontend/lib/http.ts`
- `frontend/lib/ui.tsx`

`frontend/app/page.tsx` contains only the pre-existing user change. The pre-existing
Home navigation edit in `frontend/app/projects/page.tsx` was retained alongside
this task's unreachable-auth cleanup.

### Deleted

- `frontend/components/app-sidebar.tsx`
- `frontend/components/panel.tsx`
- `frontend/components/workflow-stepper.tsx`


## 16. Alembic

`python -m alembic check`: **No new upgrade operations detected.** No migrations
or model/schema changes were created. Compileall and Alembic use `.venv/bin/python`.

## 17. Remaining technical debt

Large dataset/configuration/project pages remain substantial, but no arbitrary
line-count split was made. Domain-specific asynchronous policies and visual layouts
remain local where a shared API would obscure behavior. Exact fixture copies are
listed in the initial audit. Browser visual/security smoke verification remains
an environment-dependent follow-up. Existing FastAPI 422 deprecation warnings
were retained to avoid changing unrelated contracts.

## 18. Git status

Branch: `feature/web-systems-foundation`. 34 modified, 3 deleted,
10 untracked new files. No staged changes; no commit created. Two modified
files existed before this task. `git diff --check` passes.

```text
 M backend/api/dependencies.py
 M backend/api/routes/datasets.py
 M backend/api/routes/evolution.py
 M backend/api/routes/experiments.py
 M backend/api/routes/model_registry.py
 M backend/api/routes/projects.py
 M backend/api/routes/reporting.py
 M backend/api/routes/research_configurations.py
 M backend/integrations/sql_experiment_resolver.py
 M backend/services/datasets.py
 M backend/services/evolution_runs.py
 M backend/services/experiments.py
 M backend/services/research_configurations.py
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
 M frontend/app/research/llm-guidance-study/page.tsx
 M frontend/components/agent-activity.tsx
 D frontend/components/app-sidebar.tsx
 M frontend/components/evolution-model-registry.tsx
 M frontend/components/evolution-view.tsx
 D frontend/components/panel.tsx
 M frontend/components/project-dashboard.tsx
 M frontend/components/registered-model.tsx
 D frontend/components/workflow-stepper.tsx
 M frontend/lib/api.ts
 M frontend/lib/http.ts
 M frontend/lib/ui.tsx
?? backend/services/research_resources.py
?? docs/refactoring/duplication-audit.md
?? docs/refactoring/refactoring-report.md
?? frontend/components/error-state.tsx
?? frontend/components/evidence-fields.tsx
?? frontend/components/spinner.tsx
?? frontend/lib/errors.ts
?? frontend/lib/evolution.ts
?? frontend/lib/format.ts
?? frontend/tests/http-response.test.mjs
```
