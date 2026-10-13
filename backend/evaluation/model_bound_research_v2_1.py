"""Additive v2 execution wrapper tied to passed synthetic readiness evidence."""
import copy
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

from backend.ai.ollama import OllamaClient, describe_ollama_configuration
from backend.evaluation import bounded_research_v2_1 as b
from backend.evaluation import model_snapshot_v2_1 as m
from backend.evaluation import readiness_probe_v2_1 as p
from backend.evaluation.research_variants_v2_1 import VARIANTS, run_variant
from backend.evaluation.result_validation_v2_1 import validate_result
from backend.evaluation.study_ledger import StudyLedger, _validate_manifest
from backend.evolution.discovery_v2_1 import digest, encode


def _hash(value, field):
    if not isinstance(value, dict) or digest({k: v for k, v in value.items() if k != field}) != value.get(field):
        raise ValueError('Invalid evidence hash')


def _source_hash():
    names = ('backend/evaluation/model_bound_research_v2_1.py',
             'backend/evaluation/readiness_probe_v2_1.py', 'scripts/run_readiness_probe_v2_1.py',
             'backend/evaluation/model_snapshot_v2_1.py', 'backend/ai/ollama.py',
             'backend/ai/response_metadata.py', 'backend/ai/factory.py', 'backend/experiments/provenance.py')
    return digest({name: hashlib.sha256((b.ROOT/name).read_bytes()).hexdigest() for name in names})


def _readiness(bundle):
    if not isinstance(bundle, dict) or set(bundle) != {'pool', 'proposal'}:
        raise ValueError('Both readiness modes are required')
    reference = None
    for mode in ('pool', 'proposal'):
        item = bundle[mode]
        if not isinstance(item, dict) or set(item) != {'plan', 'receipt'}:
            raise ValueError('Invalid readiness bundle')
        plan, receipt = item['plan'], item['receipt']
        _hash(plan, 'plan_sha256')
        if (plan['protocol'] != 'readiness-probe-v2.1/1.0' or plan['mode'] != mode or
                plan['fixture'] != p._fixture(mode) or plan['reserved_calls'] != 1 or plan['reserved_fits'] != 0 or
                plan['source_sha256'] != p._source_hash() or
                receipt['status'] != 'passed_this_fixture' or p._validate_receipt(receipt, plan) != 1):
            raise ValueError('Missing or incompatible readiness pass')
        p._verify_reference(plan['reference'])
        if reference is None:
            reference = plan['reference']
        elif not p._same(reference, plan['reference']):
            raise ValueError('Readiness modes used different model settings')
    return reference


def load_readiness(root):
    """Read existing receipts; no network, generation or fitting."""
    bundle = {}
    for mode in ('pool', 'proposal'):
        directory = Path(root)/f'initial_{mode}_v1'
        ledger = StudyLedger(directory)
        if ledger.manifest['study_id'] != 'readiness-probe-v2.1':
            raise ValueError('Wrong readiness ledger')
        plan = ledger.manifest['configuration']['plan']
        receipt = json.loads((directory/'receipt.json').read_text(encoding='utf-8'),
                             object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
        def read(path):
            return json.loads(path.read_text(encoding='utf-8'),
                              object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
        key = plan['plan_sha256']
        claim = read(ledger._path(key, 'reservation'))
        outcome = read(ledger._path(key, 'outcome'))
        if (claim['manifest_sha256'] != digest(ledger.manifest) or
                claim['batch'] != {'key': key, 'fits': 0, 'calls': 1} or
                outcome['reservation_sha256'] != digest(claim) or outcome['batch_key'] != key or
                outcome['status'] != 'completed' or type(outcome['actual_calls']) is not int or
                outcome['actual_calls'] != 1 or type(outcome['actual_fits']) is not int or outcome['actual_fits'] != 0 or
                outcome['evidence']['receipt_sha256'] != receipt['receipt_sha256']):
            raise ValueError('Readiness outcome does not substantiate receipt')
        bundle[mode] = {'plan': plan, 'receipt': receipt}
    _readiness(bundle)
    return copy.deepcopy(bundle)


def _clean_code():
    code = m.collect_code_provenance()
    if code.get('git_metadata_status') != 'available' or code.get('working_tree_dirty') is not False:
        raise ValueError('A clean committed checkout is required')
    return code


def build_plan(X, y, *, readiness, variant, timeout_seconds=1800, **controls):
    """Freeze evidence and controls without metadata requests, calls or fits."""
    reference = _readiness(readiness)
    configuration = reference['configuration']
    client = OllamaClient(configuration['model_requested'], base_url=reference['endpoint'],
                          timeout_seconds=configuration['timeout_seconds'],
                          generation_options=configuration['generation_options_requested'])
    if describe_ollama_configuration(client) != configuration:
        raise ValueError('Unsupported reference configuration')
    controls = copy.deepcopy(controls)
    controls.setdefault('provider_timeout', configuration['timeout_seconds'])
    if controls['provider_timeout'] != configuration['timeout_seconds']:
        raise ValueError('Provider timeout must match readiness settings')
    guided = variant in VARIANTS and VARIANTS[variant][0] in {'pool', 'proposal'}
    provider = {'provider': 'ollama', 'model': client.model,
                'generation_options': copy.deepcopy(client.generation_options)} if guided else None
    inner = b.build_plan(X, y, variant=variant, provider=provider,
                         timeout_seconds=timeout_seconds, **controls)
    if reference["environment"] != inner["environment"]:
        raise ValueError("Readiness and search environments differ")
    value = dict(protocol='model-bound-research-v2.1/1.0', search_plan=inner,
                 readiness=copy.deepcopy(readiness), code=_clean_code(),
                 source_sha256=_source_hash(), maximum_fits=inner['maximum_fits'],
                 maximum_calls=inner['maximum_calls'],
                 maximum_selection_opportunities=inner['maximum_selection_opportunities'])
    value['plan_sha256'] = digest(value)
    return value


def create_ledger(root, plans):
    if not isinstance(plans, list) or not plans:
        raise ValueError('A finite plan list is required')
    for plan in plans:
        _hash(plan, 'plan_sha256')
        _readiness(plan['readiness'])
        inner = plan['search_plan']
        _check_runtime(plan)
        _hash(inner, 'plan_sha256')
        if (plan['protocol'] != 'model-bound-research-v2.1/1.0' or
                inner['implementation_sha256'] != b.implementation_hash() or
                plan['source_sha256'] != _source_hash() or plan['code'] != _clean_code() or
                plan['maximum_fits'] != inner['maximum_fits'] or
                plan['maximum_calls'] != inner['maximum_calls'] or
                plan['maximum_selection_opportunities'] != inner['maximum_selection_opportunities']):
            raise ValueError('Changed bound plan')
    manifest = dict(schema_version='1.0', study_id='model-bound-research-v2.1',
                    configuration={'plans': copy.deepcopy(plans)},
                    batches=[{'key': v['plan_sha256'], 'fits': v['maximum_fits'],
                              'calls': v['maximum_calls']} for v in plans],
                    total_fit_cap=sum(v['maximum_fits'] for v in plans),
                    total_call_cap=sum(v['maximum_calls'] for v in plans))
    _validate_manifest(manifest)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    return StudyLedger.create(root, manifest)


def _remaining(deadline):
    value = deadline-time.monotonic()
    if value <= 0:
        raise TimeoutError('Whole-arm deadline exhausted')
    return value


def _check_snapshot(snapshot, plan):
    _hash(snapshot, 'snapshot_sha256')
    reference = plan['readiness']['pool']['plan']['reference']
    if (not p._same(reference, snapshot) or snapshot['code'] != plan['code'] or
            snapshot.get('status') != 'metadata_observed' or
            snapshot.get('actual_generation_calls') != 0 or snapshot.get('actual_fits') != 0):
        raise ValueError('Model, settings, code or environment changed')


def _check_runtime(plan):
    inner = plan['search_plan']
    expected = (0 if VARIANTS[inner['variant']][0] == 'evolution'
                else inner['controls']['max_calls'])
    if (inner['protocol'] != 'bounded-research-v2.1/1.0' or
            inner['implementation_sha256'] != b.implementation_hash() or
            inner.get('environment') != b.current_search_environment() or
            inner['environment'] != plan['readiness']['pool']['plan']['reference']['environment'] or
            type(inner.get('maximum_selection_opportunities')) is not int or
            inner['maximum_selection_opportunities'] != expected or
            plan.get('maximum_selection_opportunities') != expected):
        raise ValueError('Search implementation, environment or opportunity budget changed')


def _check_response_metadata(metadata, plan):
    reference = plan['readiness']['pool']['plan']['reference']
    names = {reference['configuration']['model_requested'], reference['model_identity']['model_name']}
    if (not isinstance(metadata, dict) or metadata.get('model_reported') not in names or
            metadata.get('invalid_metadata_fields')):
        raise ValueError('Missing or mismatched response model identity')


class _BoundClient:
    def __init__(self, raw, plan, deadline):
        self.raw, self.plan, self.deadline = raw, plan, deadline
        self.checks, self.calls, self.binding_failed = [], [], False

    def observe(self):
        if self.plan['source_sha256'] != _source_hash():
            raise ValueError('Binding implementation changed')
        snapshot = m.capture_snapshot(self.raw, metadata_timeout_seconds=min(20, _remaining(self.deadline)))
        _check_snapshot(snapshot, self.plan)
        self.checks.append(copy.deepcopy(snapshot))

    def generate(self, prompt, *, schema=None, timeout_seconds=None):
        if self.binding_failed or len(self.calls) >= self.plan['maximum_calls']:
            raise ValueError('Binding failed or call budget exhausted')
        try:
            self.observe()
        except Exception:
            self.binding_failed = True
            raise
        row = {'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
               'status': 'dispatched', 'response_metadata': None}
        self.calls.append(row)
        try:
            limit = _remaining(self.deadline)
            if timeout_seconds is not None:
                if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                    raise ValueError('Invalid provider timeout')
                limit = min(limit, timeout_seconds)
            response = self.raw.generate(prompt, schema=schema, timeout_seconds=limit)
            row['status'] = 'returned'
            return response
        except Exception:
            row['status'] = 'provider_error'
            raise
        finally:
            row['response_metadata'] = copy.deepcopy(self.raw.last_response_metadata)
            try:
                self.observe()
                if row['status'] == 'returned':
                    _check_response_metadata(row['response_metadata'], self.plan)
            except Exception:
                self.binding_failed = True
                raise


def _perform(plan, X, y, deadline):
    inner = plan['search_plan']
    _check_runtime(plan)
    if _source_hash() != plan['source_sha256'] or _clean_code() != plan['code']:
        raise ValueError('Code changed before worker execution')
    client = None
    if inner['provider'] is not None:
        reference = plan['readiness']['pool']['plan']['reference']
        configuration = reference['configuration']
        raw = OllamaClient(configuration['model_requested'], base_url=reference['endpoint'],
                           timeout_seconds=configuration['timeout_seconds'],
                           generation_options=configuration['generation_options_requested'])
        client = _BoundClient(raw, plan, deadline)
        client.observe()
    result = run_variant(X, y, variant=inner['variant'], client=client,
                         deadline_at=deadline, **inner['controls'])
    if client is not None:
        if client.binding_failed:
            raise ValueError('Observed model binding failure')
        client.observe()
    if _source_hash() != plan['source_sha256'] or _clean_code() != plan['code']:
        raise ValueError('Code changed during worker execution')
    _check_runtime(plan)
    value = dict(status='completed', plan_sha256=plan['plan_sha256'], result=result,
                 metadata_checks=[] if client is None else client.checks,
                 generation_audit=[] if client is None else client.calls)
    value['message_sha256'] = digest(value)
    return value


def _child(path, plan, X, y, deadline):
    try:
        value = _perform(plan, X, y, deadline)
    except Exception as error:
        value = {'status': 'worker_error', 'error_type': type(error).__name__}
    b._write(path, value)


def _execute(path, plan, X, y):
    deadline = time.monotonic()+plan['search_plan']['timeout_seconds']
    process = mp.get_context('spawn').Process(target=_child, args=(path, plan, X, y, deadline), daemon=False)
    try:
        process.start()
        process.join(max(0, deadline-time.monotonic()))
        if process.is_alive():
            return {'status': 'timed_out'}
        if not Path(path).is_file():
            return {'status': 'worker_exited_without_result'}
        return json.loads(Path(path).read_text(encoding='utf-8'),
                          object_pairs_hook=m._pairs, parse_constant=m._nonfinite)
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(2)
            if process.is_alive():
                process.kill()
                process.join(2)
            if process.is_alive():
                raise RuntimeError('Worker cleanup failed; reservation retained')
            process.close()


def _validate_message(message, plan, X, y):
    _check_runtime(plan)
    _hash(message, 'message_sha256')
    inner, result = plan['search_plan'], message['result']
    if message['status'] != 'completed' or message['plan_sha256'] != plan['plan_sha256']:
        raise ValueError('Wrong worker message')
    validate_result(result, X, y, variant=inner['variant'], controls=inner['controls'])
    calls = result['actual_calls']
    for field, cap in (('actual_fits', 'maximum_fits'), ('actual_calls', 'maximum_calls'),
                       ('selection_opportunities', 'maximum_selection_opportunities')):
        if type(result[field]) is not int or not 0 <= result[field] <= plan[cap]:
            raise ValueError('Invalid bounded result accounting')
    audit, checks = message['generation_audit'], message['metadata_checks']
    if inner['provider'] is None:
        if audit or checks or calls != 0:
            raise ValueError('Non-LLM arm accessed provider')
    else:
        if len(audit) != calls or len(checks) != 2+2*calls:
            raise ValueError('Incomplete model binding evidence')
        for snapshot in checks:
            _check_snapshot(snapshot, plan)
        for row, gateway in zip(audit, result['llm_call_audit']):
            if row['status'] == 'returned':
                _check_response_metadata(row['response_metadata'], plan)
            if row['prompt_sha256'] != gateway['prompt_sha256'] or row['status'] != gateway['status']:
                raise ValueError('Provider audit disagrees with search')
    return result['actual_fits'], calls


def execute_reserved(root, plan, X, y):
    inner = plan['search_plan']
    rebuilt = build_plan(X, y, readiness=plan['readiness'], variant=inner['variant'],
                         timeout_seconds=inner['timeout_seconds'], **inner['controls'])
    if rebuilt != plan:
        raise ValueError('Bound plan, data or implementation changed')
    ledger = StudyLedger(root)
    if ledger.manifest['study_id'] != 'model-bound-research-v2.1' or plan not in ledger.manifest['configuration']['plans']:
        raise ValueError('Plan not in model-bound ledger')
    reservation = ledger.reserve(plan['plan_sha256'])
    path = Path(root)/(plan['plan_sha256']+'.worker.json')
    try:
        message = _execute(path, plan, X, y)
        if message.get('status') != 'completed':
            return ledger.record_outcome(reservation, status='inconclusive', evidence=message)
        fits, calls = _validate_message(message, plan, X, y)
        return ledger.record_outcome(reservation, status='completed', actual_fits=fits, actual_calls=calls,
            evidence={'message_sha256': message['message_sha256'], 'result_sha256': message['result']['result_sha256'],
                      'worker_file': path.name})
    except Exception as error:
        return ledger.record_outcome(reservation, status='failed', evidence={'error_type': type(error).__name__})
