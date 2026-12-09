"""Small demonstrations of timing and Python file-handling concepts."""

from functools import wraps
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar


P = ParamSpec("P")
R = TypeVar("R")


def timed(function: Callable[P, R]) -> Callable[P, R]:
    """Print elapsed time while preserving the wrapped function metadata."""
    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            print(f"{function.__name__} took {perf_counter() - started:.6f}s")

    return wrapper


@timed
def sample_operation() -> str:
    """Return a short value to demonstrate the timing decorator."""
    return "timed sample"


if __name__ == "__main__":
    print(sample_operation())
