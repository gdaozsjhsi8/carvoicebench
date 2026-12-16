"""Control-flow errors for task retries; no per-attempt archive or context."""


class AttemptIsolationError(RuntimeError):
    """Cleanup was not confirmed; starting another attempt would be unsafe."""


class PostInteractionCleanupError(AttemptIsolationError):
    """Only teardown failed after interaction/shutdown work completed.

    This does not invalidate a completed trajectory. It must never be used
    for a tick, tool delivery, or drain failure, nor to authorize session reuse.
    """


class InvalidSimulatorAttemptError(RuntimeError):
    """Invalid user input, not an agent capability failure."""

    def __init__(self, simulation):
        super().__init__(
            "User simulator hallucination detected; rerun with simulator feedback"
        )
        self.simulation = simulation
