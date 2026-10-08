# Web/System responsibility audit

Branch: `feature/web-systems-foundation`. Baseline: existing user changes in
`frontend/app/page.tsx` and `frontend/app/projects/page.tsx`; retained.
No database or API contract changes are planned. Research-owned directories
and contracts are frozen.

## Inventory before implementation

| ID | Type / severity | Original locations | Same responsibility? | Canonical location | Risk | Action |
| --- | --- | --- | --- | --- | --- | --- |
| DUP-001 | authorization / critical | projects, datasets, experiments, research_configurations, evolution, reporting, model_registry routes | yes; 404 punctuation differs | backend/api/dependencies.py | medium | centralize owned-project guard; preserve per-route detail |
| DUP-002 | database / high | services/experiments.py, research_configurations.py | yes | services/datasets.py | medium | merge project-scoped dataset-version lookup |
| DUP-003 | database / high | services/evolution_runs.py, evolution_jobs.py | yes | services/evolution_jobs.py | low | replace duplicate function with existing canonical function |
| DUP-004 | UI / medium | projects/new, projects/[id], datasets pages | yes | components/spinner.tsx | low | extract identical SVG |
| DUP-005 | formatting / medium | datasets list and detail pages | yes | lib/format.ts | low | extract byte formatter |
| DUP-006 | formatting / medium | evolution-view, project-dashboard, registered-model and agent callers | yes; missing-value text differs | lib/format.ts | low | shared four-decimal formatter with explicit fallback |
| DUP-007 | errors / high | projects/new, lib/ui.tsx | yes | lib/errors.ts | low | merge validation-detail parsing, preserve fallback |
| DUP-008 | API / high | lib/api.ts evolution and report functions | yes | lib/http.ts | medium | shared tolerant JSON parsing and typed error construction |
| DUP-009 | UI / medium | models, study, dashboard error panels | yes | components/error-state.tsx | low | extract exact alert surface |
| DUP-010 | architecture / medium | evolution-view Fields used by model, study, agent and evolution UI | yes | components/evidence-fields.tsx | low | move domain-neutral evidence fields out of evolution module |
| DUP-011 | forms / medium | project creation fieldBase, lib/ui fieldClass | yes | lib/ui.tsx | low | reuse existing field classes |
| DUP-012 | security / medium | page-local 401 redirects following apiFetch | yes, unreachable in browser | lib/http.ts existing apiFetch | medium | remove unreachable branches; retain raw XHR and server policy |
| DUP-013 | worker lifecycle / high | jobs, evolution_jobs, workers | partial | existing domain services | high | intentionally separate transactions, timestamps, recovery and last_error semantics |
| DUP-014 | workflow / low | workflow-header, workflow-stepper, new project progress | partial | existing components | low | intentionally separate presentation and step sets |
| DUP-015 | formatting / low | project relative dates, dashboard dates, ordinary timestamps | partial | existing local policies | low | retain locale/options/null differences; share identical ordinary date-time formatting |
| DUP-016 | test setup / low | register_and_login, pipeline fixtures, cleanup_user in web tests | partial | existing tests | low | retain scenario setup; report exact copies as test debt |
| DUP-017 | status / medium | status-badge and domain states | already shared | components/status-badge.tsx | low | retain canonical badge; domain result panels remain distinct |
| DUP-018 | navigation/layout / low | public home, projects header, app sidebar, workflow pages | partial | existing components | medium | retain public/authenticated and width/design distinctions |

## Inspection coverage

Frontend inventory includes every app route, all components and libraries,
Proxy, CSS, configuration, and auth tests. Backend AST/function inventory covers
all API, core, service, integration, schema, model and worker modules, plus web
tests. Semantic review concentrates on ownership boundaries, duplicated query
bodies, HTTP policies, repeated JSX, formatters and security configuration.
Large pages were reviewed for cohesive responsibilities, rather than split to
meet a line limit. The dataset uploader's streaming CSV preview and progress
transport are specific to that page; configuration/analysis controls retain
explicit domain semantics. Existing shared components are reused.

Protected research modules are read-only. No research implementation is moved.
Research contract validation and web submission policy remain separate: their
validation inputs and error contracts differ. Validation and final-test values
share presentation only, never data sources or labels.

## Verification

Results and final dispositions are recorded after implementation in the final
report. Temporary analysis scripts live under `/tmp`, outside the repository.

## Confirmed dead modules (follow-up inventory)

DUP-019: `components/app-sidebar.tsx`, `components/workflow-stepper.tsx`, and
`components/panel.tsx` have no import, re-export, JSX or dynamic-loading callers
in frontend, tests or scripts. They live outside App Router's convention-based
entry points. Action: delete (low risk). This supersedes DUP-014/DUP-018's
initial assumption that the sidebar/stepper were active alternatives. The live
workflow-header and project creation progress retain their approved differences.
Public SVG assets are retained: URL-addressable assets need stronger evidence
before deletion than an absent module import.

DUP-020 (high, database, medium risk): final boundary review identified the same
project/dataset-scoped pipeline and evaluation queries in `services/experiments.py`
and `integrations/sql_experiment_resolver.py`, plus the same ML configuration
query in `services/research_configurations.py` and that resolver. Dataset-version
lookup in the resolver also duplicates DUP-002. Action: share focused read-only
resource queries in `services/research_resources.py` and reuse the dataset service;
retain the resolver's identifier binding, translation, and validation.

DUP-021 (API, intentionally separate): study/registry successful malformed JSON
rejects; evolution/report parsing tolerates malformed JSON as null. Their error
messages also differ. Only identical tolerant policies are merged; no universal
request wrapper overrides these semantics.

DUP-022 (React behavior, intentionally separate): list loads, analysis POST,
experiment setInterval polling, recursive evolution timeout polling, and registry
mutation differ in cancellation, retry, missing-evidence and terminal rules.
No new hook is justified by matching useState/useEffect syntax alone.

Research read-only exact-body scan found no identical nontrivial function bodies
(8+ lines) across protected Python modules. Structural schema/store validation
and experiment/evolution execution remain research-owned and are not changed.
