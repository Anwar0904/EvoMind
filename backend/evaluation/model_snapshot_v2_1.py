"""Observe Ollama metadata without generation; not a readiness receipt."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

from backend.ai.ollama import describe_ollama_configuration
from backend.ai.llm_provenance import _model_metadata
from backend.evaluation.bounded_research_v2_1 import implementation_hash
from backend.evolution.discovery_v2_1 import digest, encode
from backend.evolution.environment import current_search_environment
from backend.experiments.provenance import collect_code_provenance


MAX_METADATA_BYTES = 2*1024*1024
ROOT = Path(__file__).resolve().parents[2]


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata key")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError("Nonfinite metadata")


def _request(client, route, *, deadline, body=None):
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Metadata deadline exhausted")
    request = Request(client.base_url.rstrip('/')+route,
        data=None if body is None else encode(body).encode(),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if body is None else "POST")
    with urlopen(request, timeout=min(remaining, client.timeout_seconds)) as response:
        raw = response.read(MAX_METADATA_BYTES+1)
    if len(raw) > MAX_METADATA_BYTES:
        raise ValueError("Metadata response too large")
    if time.monotonic() >= deadline:
        raise TimeoutError("Metadata deadline exhausted")
    payload = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs, parse_constant=_nonfinite)
    if not isinstance(payload, dict):
        raise ValueError("Metadata must be an object")
    return payload


def _source_hash():
    names = ("backend/evaluation/model_snapshot_v2_1.py", "backend/ai/ollama.py",
             "backend/ai/llm_provenance.py", "backend/evolution/environment.py",
             "backend/experiments/provenance.py")
    return digest({name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names})


def capture_snapshot(client, *, metadata_timeout_seconds=20):
    configuration = describe_ollama_configuration(client)
    if not isinstance(client.base_url, str) or not client.base_url.strip():
        raise ValueError("Invalid Ollama endpoint")
    options = configuration['generation_options_requested']
    if not isinstance(options, dict) or set(options) != {'temperature', 'seed', 'num_predict', 'num_ctx'}:
        raise ValueError("Explicit temperature, seed, num_predict and num_ctx required")
    if type(metadata_timeout_seconds) not in (int, float) or not math.isfinite(metadata_timeout_seconds) or not 0 < metadata_timeout_seconds <= 60:
        raise ValueError("Invalid metadata timeout")
    code, environment = collect_code_provenance(), current_search_environment()
    implementation, source = implementation_hash(), _source_hash()
    deadline = time.monotonic()+metadata_timeout_seconds
    before = _model_metadata(_request(client, '/api/tags', deadline=deadline), client.model)
    if before['status'] != 'available':
        raise ValueError("Requested model is not installed")
    version = _request(client, '/api/version', deadline=deadline).get('version')
    if not isinstance(version, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+_-]{0,79}', version):
        raise ValueError("Invalid Ollama version")
    show = _request(client, '/api/show', deadline=deadline, body={'model': before['model_name']})
    after = _model_metadata(_request(client, '/api/tags', deadline=deadline), client.model)
    if before != after:
        raise ValueError("Model metadata changed during capture")
    if (configuration != describe_ollama_configuration(client) or code != collect_code_provenance() or environment != current_search_environment() or
            implementation != implementation_hash() or source != _source_hash()):
        raise ValueError("Code or environment changed during capture")
    info, details = show.get('model_info'), show.get('details')
    if not isinstance(info, dict) or not isinstance(details, dict):
        raise ValueError("Missing model information")
    for key, value in before['details'].items():
        if details.get(key) != value:
            raise ValueError("Model details disagree between endpoints")
    architecture = info.get('general.architecture')
    if not isinstance(architecture, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', architecture):
        raise ValueError("Invalid model architecture")
    context = info.get(architecture+'.context_length')
    if context is not None and (type(context) is not int or context <= 0):
        raise ValueError("Invalid reported context length")
    if context is not None and options['num_ctx'] > context:
        raise ValueError("Requested context exceeds reported model context")
    capabilities = show.get('capabilities')
    if capabilities is not None and (not isinstance(capabilities, list) or
            any(not isinstance(v, str) or len(v)>80 for v in capabilities)):
        raise ValueError("Invalid capabilities")
    field_hashes = {}
    for key in ('template', 'system', 'parameters'):
        value = show.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid model text metadata")
        field_hashes[key] = None if value is None else hashlib.sha256(value.encode()).hexdigest()
    result = dict(protocol='model-snapshot-v2.1/1.0', status='metadata_observed',
        collected_at=datetime.now(timezone.utc).isoformat(), endpoint=client.base_url,
        configuration=copy.deepcopy(configuration), model_identity=copy.deepcopy(before),
        ollama_version=version, architecture=architecture, reported_context_length=context,
        requested_context_length=options['num_ctx'],
        context_metadata_status='not_observed' if context is None else 'within_reported_length',
        capabilities=copy.deepcopy(capabilities), model_text_sha256=field_hashes,
        code=code, environment=environment, implementation_sha256=implementation,
        metadata_source_sha256=source, metadata_requests=4, actual_generation_calls=0,
        actual_fits=0, readiness_checked=False,
        limitations=['Observed endpoint metadata; not proof of the model serving a later call.',
            'Reported model context is not evidence of effective runtime context or prompt fit.',
            'Matching before/after digests cannot rule out transient changes between requests.',
            'Requested settings and seeds do not guarantee identical model responses.'])
    result['snapshot_sha256'] = digest(result)
    return result


def save_snapshot(path, snapshot):
    body = {k: v for k, v in snapshot.items() if k != 'snapshot_sha256'}
    if digest(body) != snapshot.get('snapshot_sha256'):
        raise ValueError("Invalid snapshot hash")
    if (snapshot.get('protocol') != 'model-snapshot-v2.1/1.0' or snapshot.get('status') != 'metadata_observed' or
            type(snapshot.get('metadata_requests')) is not int or snapshot['metadata_requests'] != 4 or
            snapshot.get('readiness_checked') is not False or
            type(snapshot.get('actual_generation_calls')) is not int or snapshot['actual_generation_calls'] != 0 or
            type(snapshot.get('actual_fits')) is not int or snapshot['actual_fits'] != 0):
        raise ValueError("Invalid metadata-only snapshot")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(encode(snapshot)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    return path
