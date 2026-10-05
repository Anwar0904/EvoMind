class TerminalJobError(RuntimeError):
    """
    A deterministic terminal failure.

    The job must be marked failed without retrying.
    """
