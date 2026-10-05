from unittest.mock import Mock, patch

from backend.workers.experiment_worker import process_next_job

CLAIM = "backend.workers.experiment_worker." "claim_next_job"

COMPLETE = "backend.workers.experiment_worker." "mark_job_completed"

RETRY = "backend.workers.experiment_worker." "retry_or_fail_job"


@patch(RETRY)
@patch(COMPLETE)
@patch(CLAIM)
def test_successful_job_is_completed(
    claim,
    complete,
    retry,
):
    job = Mock()
    claim.return_value = job

    executor = Mock()

    processed = process_next_job(
        worker_id="worker-1",
        executor=executor,
    )

    assert processed is True

    executor.assert_called_once()
    complete.assert_called_once()
    retry.assert_not_called()


@patch(RETRY)
@patch(COMPLETE)
@patch(CLAIM)
def test_failed_execution_uses_retry_policy(
    claim,
    complete,
    retry,
):
    job = Mock()
    claim.return_value = job

    executor = Mock(side_effect=RuntimeError("temporary failure"))

    processed = process_next_job(
        worker_id="worker-1",
        executor=executor,
    )

    assert processed is True

    retry.assert_called_once()
    complete.assert_not_called()


@patch(RETRY)
@patch(COMPLETE)
@patch(CLAIM)
def test_empty_queue_does_nothing(
    claim,
    complete,
    retry,
):
    claim.return_value = None

    executor = Mock()

    processed = process_next_job(
        worker_id="worker-1",
        executor=executor,
    )

    assert processed is False

    executor.assert_not_called()
    complete.assert_not_called()
    retry.assert_not_called()
