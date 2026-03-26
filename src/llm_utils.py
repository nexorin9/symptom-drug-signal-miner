"""LLM utility functions with retry and timeout support."""

import sys
import time
from functools import wraps
from typing import Callable, Optional, TypeVar, Any

from .logging_config import get_logger

logger = get_logger("llm_utils")

# Default timeout for LLM API calls (in seconds)
DEFAULT_TIMEOUT = 60

# Default retry configuration
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 2.0  # seconds
DEFAULT_RETRY_BACKOFF = 2.0  # exponential backoff multiplier


T = TypeVar("T")


class LLMError(Exception):
    """Base exception for LLM-related errors."""
    pass


class LLMTimeoutError(LLMError):
    """Exception raised when LLM API call times out."""
    pass


class LLMRetryError(LLMError):
    """Exception raised when all retry attempts fail."""
    pass


def with_retry(
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    backoff: float = DEFAULT_RETRY_BACKOFF,
    exceptions: tuple = (Exception,),
    on_retry: Optional[Callable[[Exception, int], None]] = None,
) -> Callable:
    """Decorator to add retry logic to a function.

    Args:
        max_retries: Maximum number of retry attempts.
        retry_delay: Initial delay between retries (seconds).
        backoff: Multiplier for delay after each retry.
        exceptions: Tuple of exceptions to catch and retry.
        on_retry: Optional callback function(exception, attempt_number) called on each retry.

    Returns:
        Decorated function with retry logic.
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            current_delay = retry_delay

            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == max_retries:
                        logger.error(
                            f"{func.__name__} failed after {max_retries} attempts: {e}"
                        )
                        raise

                    logger.warning(
                        f"{func.__name__} attempt {attempt}/{max_retries} failed: {e}. "
                        f"Retrying in {current_delay:.1f}s..."
                    )

                    if on_retry:
                        on_retry(e, attempt)

                    time.sleep(current_delay)
                    current_delay *= backoff

            # This should never be reached, but just in case
            if last_exception:
                raise last_exception
            raise LLMRetryError(f"{func.__name__} failed after {max_retries} retries")

        return wrapper
    return decorator


def call_with_timeout(
    func: Callable[..., T],
    timeout: float = DEFAULT_TIMEOUT,
    *args,
    **kwargs
) -> T:
    """Call a function with a timeout using a simple polling approach.

    Note: This is a best-effort timeout implementation. For production use,
    consider using asyncio with aiohttp or similar async HTTP client.

    Args:
        func: Function to call.
        timeout: Timeout in seconds.
        *args: Positional arguments for func.
        **kwargs: Keyword arguments for func.

    Returns:
        Result from func.

    Raises:
        LLMTimeoutError: If the call exceeds the timeout.
    """
    import threading
    from queue import Queue, Empty

    result_queue: Queue = Queue()
    error_queue: Queue = Queue()

    def target():
        try:
            result = func(*args, **kwargs)
            result_queue.put(("success", result))
        except Exception as e:
            error_queue.put(("error", e))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)

    if thread.is_alive():
        # Thread is still running, call timed out
        logger.error(f"LLM call timed out after {timeout}s")
        raise LLMTimeoutError(f"LLM call timed out after {timeout}s")

    if not error_queue.empty():
        _, error = error_queue.get_nowait()
        raise error

    if not result_queue.empty():
        _, result = result_queue.get_nowait()
        return result

    raise LLMError("Unexpected error: no result and no error from LLM call")


class LLMCaller:
    """Class to handle LLM API calls with retry and timeout support."""

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: float = DEFAULT_TIMEOUT,
        verbose: bool = False,
    ):
        """Initialize LLM caller.

        Args:
            max_retries: Maximum number of retry attempts.
            timeout: Timeout for each call in seconds.
            verbose: Whether to print verbose output.
        """
        self.max_retries = max_retries
        self.timeout = timeout
        self.verbose = verbose

    def call(self, func: Callable[..., str], *args, **kwargs) -> str:
        """Call an LLM function with retry and timeout.

        Args:
            func: LLM function to call (e.g., call_openai, call_anthropic).
            *args: Positional arguments for func.
            **kwargs: Keyword arguments for func.

        Returns:
            LLM response string.

        Raises:
            LLMRetryError: If all retries fail.
            LLMTimeoutError: If call times out.
        """
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                if self.verbose:
                    logger.debug(f"LLM call attempt {attempt}/{self.max_retries}")

                # Use threading for timeout
                result = call_with_timeout(func, self.timeout, *args, **kwargs)

                if self.verbose:
                    logger.debug(f"LLM call succeeded on attempt {attempt}")

                return result

            except LLMTimeoutError:
                last_error = LLMTimeoutError(
                    f"LLM call timed out after {self.timeout}s (attempt {attempt}/{self.max_retries})"
                )
                logger.warning(str(last_error))

            except Exception as e:
                last_error = e
                logger.warning(
                    f"LLM call failed on attempt {attempt}/{self.max_retries}: {e}"
                )

            if attempt < self.max_retries:
                delay = DEFAULT_RETRY_DELAY * (DEFAULT_RETRY_BACKOFF ** (attempt - 1))
                logger.info(f"Retrying LLM call in {delay:.1f}s...")
                time.sleep(delay)

        # All retries exhausted
        logger.error(f"LLM call failed after {self.max_retries} attempts")
        raise LLMRetryError(
            f"LLM call failed after {self.max_retries} attempts: {last_error}"
        )


def create_llm_caller(verbose: bool = False) -> LLMCaller:
    """Create an LLMCaller instance with default settings.

    Args:
        verbose: Whether to enable verbose output.

    Returns:
        Configured LLMCaller instance.
    """
    return LLMCaller(
        max_retries=DEFAULT_MAX_RETRIES,
        timeout=DEFAULT_TIMEOUT,
        verbose=verbose,
    )
