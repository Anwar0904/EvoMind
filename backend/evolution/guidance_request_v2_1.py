"""Byte-bounded guidance requests and local rejection diagnostics."""
import copy
import hashlib
import json
import time


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _id(value):
    return hashlib.sha256(_encode(value).encode()).hexdigest()


class Rejected(ValueError):
    pass


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Rejected("duplicate_json_keys")
        result[key] = value
    return result


def _nonfinite(value):
    raise Rejected("nonfinite_json")


def _decode(text, decision):
    if not isinstance(text, str):
        raise Rejected("response_type")
    try:
        raw = text.encode("utf-8")
    except UnicodeError:
        raise Rejected("response_encoding")
    decision.update(response_bytes=len(raw), response_sha256=hashlib.sha256(raw).hexdigest())
    if len(raw) > 8192:
        raise Rejected("response_too_large")
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_nonfinite)
    except Rejected:
        raise
    except (ValueError, RecursionError):
        raise Rejected("invalid_json")


def request_candidate(client, payload, schema, options, known, grid, *, mode, timeout_seconds, max_request_bytes, deadline_at=None):
    if type(max_request_bytes) is not int or not 1 <= max_request_bytes <= 1048576:
        raise ValueError("Invalid request byte limit")
    if mode not in {"pool", "proposal"}:
        raise ValueError("Invalid guidance mode")
    prompt = _encode(payload)
    request = _encode({"prompt": prompt, "schema": schema}).encode("utf-8")
    decision = dict(prompt_sha256=_id(payload), request_sha256=hashlib.sha256(request).hexdigest(),
                    request_bytes=len(request), max_request_bytes=max_request_bytes,
                    response_bytes=None, response_sha256=None, provider_called=False,
                    status="skipped", reason="request_too_large")
    if len(request) > max_request_bytes:
        return None, decision
    if deadline_at is not None:
        remaining = deadline_at - time.monotonic()
        if remaining <= 0:
            decision["reason"] = "search_deadline"
            return None, decision
        timeout_seconds = min(timeout_seconds, remaining)
    decision.update(status="rejected", reason="provider_error", provider_called=True)
    try:
        response = client.generate(prompt, schema=copy.deepcopy(schema), timeout_seconds=timeout_seconds)
    except Exception as error:
        decision["error_type"] = type(error).__name__
        return None, decision
    try:
        parsed = _decode(response, decision)
        if not isinstance(parsed, dict):
            raise Rejected("response_shape")
        if mode == "pool":
            if set(parsed) != {"candidate_id"}:
                raise Rejected("response_shape")
            ident = parsed["candidate_id"]
            if type(ident) is not str:
                raise Rejected("candidate_id_type")
            if ident in known:
                decision["rejected_candidate_id"] = ident
                raise Rejected("repeated_configuration")
            if ident not in options:
                raise Rejected("candidate_not_in_pool")
        else:
            if set(parsed) != {"model", "parameters", "imputer", "scaler", "features"}:
                raise Rejected("response_shape")
            try:
                ident = _id(parsed)
            except (ValueError, RecursionError):
                raise Rejected("nonfinite_or_invalid_configuration")
            if ident in known:
                decision["rejected_candidate_id"] = ident
                raise Rejected("repeated_configuration")
            if ident not in {_id(spec) for spec in grid}:
                raise Rejected("outside_search_space")
            if ident not in options:
                raise Rejected("configuration_not_available")
        proposed = options[ident]
        if _id(proposed) != ident or (mode == "proposal" and _encode(proposed) != _encode(parsed)):
            raise Rejected("noncanonical_configuration")
        decision.update(status="accepted", reason="valid_unseen_configuration", candidate_id=ident)
        return copy.deepcopy(proposed), decision
    except Rejected as error:
        decision.update(reason=str(error), error_type="ValueError")
        return None, decision
    except Exception as error:
        decision.update(reason="local_validation_error", error_type=type(error).__name__)
        return None, decision
