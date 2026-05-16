import time


def now() -> float:
    """Monotonic timestamp in seconds. Used for all frame alignment."""
    return time.monotonic()
