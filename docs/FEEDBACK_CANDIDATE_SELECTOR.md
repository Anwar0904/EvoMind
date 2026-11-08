# Measured-feedback candidate bridge

Status: standalone bridge; tested with mocks. The existing search loop and frozen
study path are unchanged. This is not yet a selectable end-to-end search strategy.

`FeedbackCandidateSelector(client, space, **selector_options)` composes
`CandidateIDSelector` with the existing compact measured-feedback builder.
`propose(measured, failed, pending, *, read_current_known,
remaining_evaluations, feedback_limit=5)` accepts the existing evaluation shapes:
measured records contain pipeline, metrics.f1_macro, and converged; failed
records contain pipeline and optional error_type; pending is a pipeline list.

All supplied configurations are canonicalized against the validated grid before
feedback or provider calls. Measured scores must be finite values in [0,1] and
convergence must be boolean. The bridge projects records into measured feedback,
retaining bounded convergence categories and removing raw errors, warnings, and
unneeded fields. Caller-supplied metrics must come from validation data in the
same search context, never reserved-test results. This bridge cannot certify that
provenance. Feedback limit is 1..5; the underlying selector retains its 12000-byte
feedback bound and fails closed rather than silently truncating evidence.

A zero supplied fit budget returns fit_budget_exhausted without a provider call.
No measured records returns feedback_not_ready. A nonconverged measured record
can supply feedback, but is not treated as a best converged score. The underlying
selector handles exhaustion, call limits, and rejection without automatic retries.

After a valid selection, read_current_known() must return the complete current
evaluated/failed/pending pipeline list. The bridge canonicalizes this snapshot
and combines it with the initial exclusions. A newly known selection returns
stale_candidate, retaining the selection record but exposing no top-level
pipeline for handoff. A reader exception or invalid snapshot returns
admission_failed. Only ready exposes a top-level pipeline and candidate ID.
It means eligibility at the snapshot check, not fit authorization.

This sequential object keeps in-memory call counters and accepted-selection
exclusions. There are no fits, writes to stores, or raw data reads. A ready
proposal still needs an atomic execution claim, current fit/time budget
reservation, and lineage/ledger persistence. The supplied remaining_evaluations
is a snapshot, not a concurrent budget reservation. Rejected admission consumes
the call already made and is not automatically retried. Failed or stale selections
remain excluded inside this instance; restarting must retain the external ledger.

Next: an opt-in search-loop path with authoritative budgets, deadline forwarding,
lineage, record contracts, and resume policy. Validate it offline before freezing
any new live protocol. Random-selector comparisons must receive identical pool
snapshots and feedback. No LLM benefit or novel research result is established by
these mock tests. Keep the prior frozen study evidence intact.
