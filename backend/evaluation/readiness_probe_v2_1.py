"""A single reserved generation attempt on a synthetic v2 guidance fixture."""
import copy
import hashlib
import math
import multiprocessing as mp
import random
import threading
import time
from pathlib import Path

import pandas as pd

from backend.ai.ollama import OllamaClient, describe_ollama_configuration
from backend.evaluation import model_snapshot_v2_1 as m
from backend.evaluation.bounded_research_v2_1 import _write
from backend.evaluation.fold_worker_v2 import _watchdog
from backend.evaluation.study_ledger import StudyLedger
from backend.evolution import discovery_v2_1 as d
from backend.evolution.context_v2 import development_profile, measured_memory, FEEDBACK_POLICY
from backend.evolution.guidance_request_v2_1 import request_candidate
from backend.evolution.novelty_v2_1 import proposal_novelty


STABLE = ('endpoint', 'configuration', 'model_identity', 'ollama_version', 'architecture',
          'reported_context_length', 'requested_context_length', 'capabilities',
          'model_text_sha256', 'environment', 'implementation_sha256', 'metadata_source_sha256')


def _same(left, right):
    return d.encode({k: left[k] for k in STABLE}) == d.encode({k: right[k] for k in STABLE})


def _source_hash():
    names = ('backend/evaluation/readiness_probe_v2_1.py', 'scripts/run_readiness_probe_v2_1.py',
             'backend/ai/response_metadata.py', 'backend/evolution/guidance_request_v2_1.py')
    return d.digest({name: hashlib.sha256((m.ROOT/name).read_bytes()).hexdigest() for name in names})


def _verify_reference(reference):
    if d.digest({k: v for k, v in reference.items() if k != 'snapshot_sha256'}) != reference.get('snapshot_sha256'):
        raise ValueError('Invalid snapshot hash')
    if (reference.get('protocol') != 'model-snapshot-v2.1/1.0' or reference.get('status') != 'metadata_observed' or
            reference.get('readiness_checked') is not False or reference.get('actual_fits') != 0 or
            reference.get('actual_generation_calls') != 0 or reference['model_identity']['status'] != 'available'):
        raise ValueError('Invalid metadata-only reference')
    if (reference['implementation_sha256'] != m.implementation_hash() or
            reference['metadata_source_sha256'] != m._source_hash() or
            reference['environment'] != m.current_search_environment()):
        raise ValueError('Reference implementation or environment changed')
    context = reference['reported_context_length']
    if type(context) is not int or context < reference['requested_context_length']:
        raise ValueError('Known compatible context metadata required')


def _fixture(mode):
    grid = d.search_space()
    rng = random.Random(17)
    records = []
    for family in sorted({s['model'] for s in grid}):
        spec = rng.choice([s for s in grid if s['model'] == family])
        records.append(dict(candidate_id=d.digest(spec), pipeline=spec, mean_f1=.5,
                            fold_scores=[.5]*3, errors=[], converged=True))
    known = {r['candidate_id'] for r in records}
    unseen = [s for s in grid if d.digest(s) not in known]
    pool_rng = random.Random(int(d.digest({'seed': 17, 'stream': 'pool'}), 16))
    options = {d.digest(s): s for s in (pool_rng.sample(unseen, 10) if mode == 'pool' else unseen)}
    X = pd.DataFrame({'numeric_0': [float(i) for i in range(24)],
                      'numeric_1': [float(i % 5) for i in range(24)]})
    y = pd.Series([0, 1]*12)
    payload = dict(protocol='discovery-v2.1', feedback=measured_memory(records, grid),
        instruction='Choose an unseen configuration to improve measured macro F1.',
        dataset_summary=development_profile(X, y, numeric_columns=list(X), categorical_columns=[]),
        feedback_policy=FEEDBACK_POLICY,
        readiness_fixture_notice='Synthetic data and invented .5 scores; no measured research evidence.')
    if mode == 'pool':
        schema = {'type': 'object', 'properties': {'candidate_id': {'type': 'string', 'enum': list(options)}},
                  'required': ['candidate_id'], 'additionalProperties': False}
        payload['candidates'] = options
    else:
        schema = d.proposal_response_schema(grid, known)
        payload.update(allowed_space=d.proposal_schema(grid), excluded_ids=sorted(known))
        payload.update(proposal_novelty(grid, known))
    return dict(payload=payload, schema=schema, options=options, known=sorted(known), grid=grid)


def prepare_probe(reference, *, mode='pool', timeout_seconds=360):
    if mode not in {'pool', 'proposal'}:
        raise ValueError('Unknown probe mode')
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 600:
        raise ValueError('Invalid probe timeout')
    _verify_reference(reference)
    configuration = reference['configuration']
    client = OllamaClient(configuration['model_requested'], base_url=reference['endpoint'],
        timeout_seconds=configuration['timeout_seconds'], generation_options=configuration['generation_options_requested'])
    if describe_ollama_configuration(client) != configuration:
        raise ValueError('Invalid reference configuration')
    code = m.collect_code_provenance()
    if code.get('git_metadata_status') != 'available' or code.get('working_tree_dirty') is not False:
        raise ValueError('Clean committed code required')
    fixture = _fixture(mode)
    size = len(d.encode({'prompt': d.encode(fixture['payload']), 'schema': fixture['schema']}).encode())
    if size > 24000:
        raise ValueError('Fixture exceeds request byte cap')
    plan = dict(protocol='readiness-probe-v2.1/1.0', mode=mode, reference=copy.deepcopy(reference),
                fixture=fixture, timeout_seconds=timeout_seconds, max_request_bytes=24000,
                reserved_calls=1, reserved_fits=0, code=code, source_sha256=_source_hash())
    plan['plan_sha256'] = d.digest(plan)
    return plan


def _remaining(deadline):
    value = deadline-time.monotonic()
    if value <= 0:
        raise TimeoutError('Probe deadline exhausted')
    return value


class _Metered:
    def __init__(self, raw, dispatch_path):
        self.raw, self.dispatch_path, self.calls = raw, dispatch_path, 0

    def generate(self, *args, **kwargs):
        if self.calls:
            raise ValueError('Single-call probe cap exhausted')
        if self.dispatch_path is not None:
            _write(self.dispatch_path, {'reserved_generation_attempts': 1})
        self.calls += 1
        return self.raw.generate(*args, **kwargs)


def _perform(plan, raw, *, deadline, dispatch_path=None):
    started = time.monotonic()
    meter = _Metered(raw, dispatch_path)
    decision = metadata = before = after = None
    status, reason, error_type = 'probe_failed', 'preflight_failed', None
    try:
        if _source_hash() != plan['source_sha256']:
            raise ValueError('Probe source changed')
        before = m.capture_snapshot(raw, metadata_timeout_seconds=min(20, _remaining(deadline)))
        if before['code'] != plan['code'] or not _same(plan['reference'], before):
            raise ValueError('Observed metadata differs from reference')
        fixture = plan['fixture']
        _, decision = request_candidate(meter, fixture['payload'], fixture['schema'], fixture['options'],
            set(fixture['known']), fixture['grid'], mode=plan['mode'],
            timeout_seconds=min(raw.timeout_seconds, _remaining(deadline)),
            max_request_bytes=plan['max_request_bytes'], deadline_at=deadline)
        metadata = copy.deepcopy(raw.last_response_metadata)
        reason = decision['reason']
        reason = 'post_call_metadata_failed'
        after = m.capture_snapshot(raw, metadata_timeout_seconds=min(20, _remaining(deadline)))
        reason = decision['reason']
        if _source_hash() != plan['source_sha256'] or after['code'] != plan['code'] or not _same(before, after):
            reason = 'metadata_changed_after_call'
        elif decision['status'] == 'accepted':
            reason = 'provider_metadata_incomplete'
            if isinstance(metadata, dict) and metadata.get('usage_status') == 'available':
                counts = metadata['token_usage']
                prompt, output = counts['prompt_eval_count'], counts['eval_count']
                names = {before['model_identity']['model_name'], raw.model}
                if (type(prompt) is int and prompt > 0 and type(output) is int and output > 0 and
                        output <= raw.generation_options['num_predict'] and
                        metadata.get('model_reported') in names and metadata.get('completion_reason') == 'stop' and
                        not metadata.get('invalid_token_fields') and not metadata.get('invalid_metadata_fields')):
                    reason = 'insufficient_reported_context_margin'
                    if prompt+output+256 <= raw.generation_options['num_ctx']:
                        status, reason = 'passed_this_fixture', 'valid_response_and_reported_usage'
    except Exception as error:
        error_type = type(error).__name__
    result = dict(protocol='readiness-probe-v2.1/1.0', plan_sha256=plan['plan_sha256'], mode=plan['mode'],
        status=status, reason=reason, error_type=error_type, actual_fits=0,
        generation_attempts=meter.calls, elapsed_seconds=time.monotonic()-started,
        decision=decision, provider_response_metadata=metadata, before=before, after=after,
        scope='One synthetic initial guidance fixture; not general readiness or LLM benefit.',
        context_fit_basis='Provider-reported counts only; silent input truncation is not independently ruled out.')
    result['receipt_sha256'] = d.digest(result)
    return result


def _child(path, dispatch_path, plan, deadline):
    done = threading.Event()
    threading.Thread(target=_watchdog, args=(deadline, done, mp.parent_process()), daemon=True).start()
    try:
        configuration = plan['reference']['configuration']
        raw = OllamaClient(configuration['model_requested'], base_url=plan['reference']['endpoint'],
            timeout_seconds=configuration['timeout_seconds'], generation_options=configuration['generation_options_requested'])
        _write(path, _perform(plan, raw, deadline=deadline, dispatch_path=dispatch_path))
    finally:
        done.set()


def _execute(path, dispatch_path, plan, *, worker=_child):
    deadline = time.monotonic()+plan['timeout_seconds']
    process = mp.get_context('spawn').Process(target=worker, args=(path, dispatch_path, plan, deadline), daemon=True)
    try:
        process.start()
        process.join(max(0, deadline-time.monotonic()))
        if process.is_alive() or not Path(path).is_file():
            return None
        import json
        return json.loads(Path(path).read_text(), object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            if process.is_alive():
                raise RuntimeError('Probe cleanup failed; reservation retained')
            process.close()


def _validate_receipt(receipt, plan):
    body = {k: v for k, v in receipt.items() if k != 'receipt_sha256'}
    calls = receipt['generation_attempts']
    elapsed = receipt['elapsed_seconds']
    if (d.digest(body) != receipt.get('receipt_sha256') or receipt['plan_sha256'] != plan['plan_sha256'] or
            receipt['protocol'] != 'readiness-probe-v2.1/1.0' or receipt['mode'] != plan['mode'] or
            type(calls) is not int or not 0 <= calls <= 1 or type(receipt['actual_fits']) is not int or receipt['actual_fits'] != 0 or
            type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0 or
            receipt['status'] not in {'probe_failed', 'passed_this_fixture'}):
        raise ValueError('Invalid probe receipt')
    decision = receipt['decision']
    if decision is not None:
        fixture = plan['fixture']
        request = d.encode({'prompt': d.encode(fixture['payload']), 'schema': fixture['schema']}).encode()
        if (type(decision['provider_called']) is not bool or int(decision['provider_called']) != calls or
                decision['prompt_sha256'] != d.digest(fixture['payload']) or
                decision['request_sha256'] != hashlib.sha256(request).hexdigest() or
                type(decision['request_bytes']) is not int or decision['request_bytes'] != len(request)):
            raise ValueError('Invalid probe decision linkage')
    if receipt['status'] == 'passed_this_fixture':
        if not isinstance(decision, dict):
            raise ValueError('Missing accepted probe decision')
        response_hash = decision.get('response_sha256')
        response_bytes = decision.get('response_bytes')
        if (decision.get('reason') != 'valid_unseen_configuration' or
                type(response_bytes) is not int or not 0 < response_bytes <= 8192 or
                not isinstance(response_hash, str) or len(response_hash) != 64 or
                any(c not in '0123456789abcdef' for c in response_hash) or
                type(decision.get('max_request_bytes')) is not int or
                decision['max_request_bytes'] != plan['max_request_bytes'] or
                decision['request_bytes'] > plan['max_request_bytes'] or
                'error_type' in decision or 'rejected_candidate_id' in decision):
            raise ValueError('Inconsistent accepted probe response evidence')
        before, after, metadata = receipt['before'], receipt['after'], receipt['provider_response_metadata']
        usage = metadata['token_usage']
        prompt, output = usage['prompt_eval_count'], usage['eval_count']
        configuration = plan['reference']['configuration']
        options = configuration['generation_options_requested']
        if (calls != 1 or decision['status'] != 'accepted' or decision['candidate_id'] not in plan['fixture']['options'] or
                receipt['error_type'] is not None or not _same(before, after) or not _same(plan['reference'], before) or
                before['code'] != plan['code'] or after['code'] != plan['code'] or
                metadata['usage_status'] != 'available' or metadata['completion_reason'] != 'stop' or
                metadata['model_reported'] not in {configuration['model_requested'], before['model_identity']['model_name']} or
                metadata['invalid_token_fields'] or metadata['invalid_metadata_fields'] or
                type(prompt) is not int or prompt <= 0 or type(output) is not int or not 0 < output <= options['num_predict'] or
                prompt+output+256 > options['num_ctx']):
            raise ValueError('Unsubstantiated probe pass')
    return calls


def run_reserved(root, plan):
    if prepare_probe(plan['reference'], mode=plan['mode'], timeout_seconds=plan['timeout_seconds']) != plan:
        raise ValueError('Probe plan or source changed')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    key = plan['plan_sha256']
    manifest = dict(schema_version='1.0', study_id='readiness-probe-v2.1', configuration={'plan': plan},
                    batches=[dict(key=key, fits=0, calls=1)], total_fit_cap=0, total_call_cap=1)
    ledger = StudyLedger.create(root, manifest)
    reservation = ledger.reserve(key)
    try:
        receipt = _execute(root/'receipt.json', root/'dispatch.json', plan)
        if receipt is None:
            return ledger.record_outcome(reservation, status='inconclusive', evidence={'reason': 'probe_timed_out_or_exited'})
        calls = _validate_receipt(receipt, plan)
        return ledger.record_outcome(reservation, status='completed' if receipt['status'] == 'passed_this_fixture' else 'failed',
            actual_fits=0, actual_calls=calls, evidence={'receipt_sha256': receipt['receipt_sha256'],
            'probe_status': receipt['status'], 'reason': receipt['reason'], 'elapsed_seconds': receipt['elapsed_seconds']})
    except Exception as error:
        return ledger.record_outcome(reservation, status='failed', evidence={'error_type': type(error).__name__})
