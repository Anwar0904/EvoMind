# Guidance request bounds and diagnostics for discovery v2

The engine accepts max_request_bytes (default 24,000; integer 1..1,048,576).
The bounded plan freezes this control for all six variants. The implementation
fingerprint includes guidance_request_v2.py. Existing frozen plans and ledgers
must not be edited or reused after this change; prepare a new protocol/ledger.

Before a provider call, the helper encodes the complete prompt string and response
schema as canonical JSON: {"prompt": prompt_string, "schema": response_schema}.
The byte count includes string escaping and schema content. This is an application
request representation, not the provider's HTTP envelope: model options, chat
wrappers and tokenizer overhead are not included. It is not a token limit or a
proof that a request fits a particular model's context. Model-specific readiness
and context checks remain necessary. The helper does not truncate feedback,
exclusions or schemas to make a request fit.

An oversized request records skipped/request_too_large and starts no provider
call. A deadline expiring before dispatch records skipped/search_deadline.
The evolutionary candidate remains available as fallback, within the existing
fit/deadline budgets. Skips do not consume a provider-call allowance. Subsequent
scheduled slots can independently skip again; no provider response is retried.

Provider errors and locally rejected responses consume one dispatched call.
Rejection reasons distinguish malformed JSON, duplicate keys, nonfinite JSON,
response shape/type/encoding/size, repeated configurations, unknown pool IDs,
outside-space proposals and unavailable/noncanonical configurations. Responses
are limited to 8,192 UTF-8 bytes before JSON parsing, after transport receipt;
this is not a network download bound. Accepted responses must match an available,
valid, unseen configuration. Acceptance does not mean fitted, winning or useful.

Each LLM decision records request bytes/limit, prompt/request hashes, status,
reason and provider_called. Validly encoded text responses record size/hash;
raw responses and provider error messages are not stored. Error class names are
retained. The existing role gateway continues to audit dispatched calls only.

These checks improve reliability and research observability. They do not measure
or establish an LLM advantage. No live experiment is started by installation.
