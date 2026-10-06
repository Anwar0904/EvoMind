from __future__ import annotations

import os
import socket

from backend.core.config import settings
from backend.workers.evolution_worker import (
    run_evolution_worker,
)
from backend.workers.research_evolution_executor import (
    execute_research_evolution_job,
)


def main() -> None:
    worker_id = (
        f"{socket.gethostname()}:{os.getpid()}"
    )

    # Current Web/System schema allows a search
    # timeout of at most 3600 seconds.
    if (
        settings.evolution_worker_stale_after_seconds
        <= 3600
    ):
        raise RuntimeError(
            "Evolution worker stale threshold "
            "must exceed the maximum permitted "
            "search timeout."
        )

    run_evolution_worker(
        worker_id=worker_id,
        executor=(
            execute_research_evolution_job
        ),
        poll_interval_seconds=(
            settings
            .evolution_worker_poll_interval_seconds
        ),
        stale_after_seconds=(
            settings
            .evolution_worker_stale_after_seconds
        ),
    )


if __name__ == "__main__":
    main()
