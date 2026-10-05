from __future__ import annotations

import os
import socket

from backend.core.config import settings
from backend.core.policy import ResourcePolicy
from backend.workers.experiment_worker import (
    run_worker,
)
from backend.workers.research_job_executor import (
    execute_research_job,
)


def main() -> None:
    policy = ResourcePolicy()

    stale_after = (
        settings.experiment_worker_stale_after_seconds
    )

    if (
        stale_after
        <= policy.max_timeout_seconds
    ):
        raise RuntimeError(
            "Experiment worker stale threshold must "
            "be greater than the maximum research "
            "execution timeout."
        )

    worker_id = (
        f"{socket.gethostname()}:{os.getpid()}"
    )

    print(
        "Starting EvoMind experiment worker "
        f"[{worker_id}]"
    )

    run_worker(
        worker_id=worker_id,
        executor=execute_research_job,
        poll_interval_seconds=(
            settings
            .experiment_worker_poll_interval_seconds
        ),
        stale_after_seconds=stale_after,
    )


if __name__ == "__main__":
    main()
