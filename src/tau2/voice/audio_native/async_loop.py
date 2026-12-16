"""Background async event loop for discrete-time adapters.

Multiple audio-native adapters need to bridge synchronous adapter methods
(``connect``, ``run_tick``, ``disconnect``) with an asynchronous provider
layer.  This module provides a thin helper that manages a dedicated
``asyncio`` event loop running in a daemon thread and exposes a blocking
``run_coroutine`` method for scheduling work on it.
"""

import asyncio
import threading
import time
from concurrent.futures import (
    CancelledError as FutureCancelledError,
)
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from concurrent.futures import (
    TimeoutError as FutureTimeoutError,
)
from typing import Any, Optional, TypeVar

T = TypeVar("T")


class BackgroundAsyncLoop:
    """Manages a background thread running an asyncio event loop.

    Usage::

        bg = BackgroundAsyncLoop()
        bg.start()

        result = bg.run_coroutine(some_async_fn(), timeout=30.0)

        bg.stop()
    """

    _STARTUP_TIMEOUT_SECONDS = 5.0
    _THREAD_JOIN_TIMEOUT_SECONDS = 5.0

    def __init__(self, *, executor_workers: int | None = None) -> None:
        if executor_workers is not None and executor_workers < 1:
            raise ValueError("executor_workers must be positive")
        self._executor_workers = executor_workers
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._started = threading.Event()
        self._startup_finished = threading.Event()
        self._startup_aborted = threading.Event()
        self._startup_error: Optional[BaseException] = None
        # This set is accessed only from the background event loop.  Tracking
        # submitted work lets a synchronous timeout wait for cancellation
        # cleanup before its caller proceeds to ``stop()``.
        self._active_tasks: set[asyncio.Task[Any]] = set()
        # These futures belong to synchronous callers waiting in
        # ``run_coroutine``.  They can be cancelled from the caller that owns
        # ``stop()`` before the background loop is stopped.
        self._submitted_futures: set[Future[Any]] = set()
        self._submitted_futures_lock = threading.Lock()
        # Serializes the full start/stop lifecycle.  asyncio event-loop close
        # is not safe to invoke concurrently from two cleanup threads.
        self._lifecycle_lock = threading.Lock()
        self._accepting_submissions = False

    @property
    def loop(self) -> Optional[asyncio.AbstractEventLoop]:
        """The underlying event loop, or ``None`` if not started."""
        return self._loop

    @property
    def is_running(self) -> bool:
        """``True`` when the background loop is alive and usable."""
        return self._loop is not None and self._loop.is_running()

    def start(self) -> None:
        """Start the background thread and event loop.

        This is a no-op if the loop is already running.
        """
        with self._lifecycle_lock:
            self._start_locked()

    def _start_locked(self) -> None:
        """Start the loop while holding ``_lifecycle_lock``."""
        if self.is_running and self._accepting_submissions:
            return

        # A previous stop always clears these fields after joining its thread.
        # Refuse to create a second loop if a caller races with shutdown.
        if self._loop is not None or self._thread is not None:
            raise RuntimeError("BackgroundAsyncLoop is still shutting down.")

        self._started.clear()
        self._startup_finished.clear()
        self._startup_aborted.clear()
        self._startup_error = None

        def _mark_started() -> None:
            if self._startup_aborted.is_set():
                # A timed-out caller must not acquire a late usable loop.
                self._loop.stop()
                return
            self._started.set()
            self._startup_finished.set()

        def _run_loop() -> None:
            try:
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
                if self._executor_workers is not None:
                    self._loop.set_default_executor(ThreadPoolExecutor(
                        max_workers=self._executor_workers,
                        thread_name_prefix="audio-native-codec",
                    ))
                if self._startup_aborted.is_set():
                    return
                # Readiness requires run_forever, not merely a loop object.
                self._loop.call_soon(_mark_started)
                self._loop.run_forever()
            except BaseException as error:
                if self._started.is_set():
                    raise  # Preserve the existing post-start thread error path.
                self._startup_error = error
            finally:
                try:
                    if (
                        not self._started.is_set()
                        and self._loop is not None
                        and not self._loop.is_running()
                        and not self._loop.is_closed()
                    ):
                        # Also dispose a loop created after start() timed out.
                        # No coroutine submissions are accepted before ready.
                        self._loop.close()
                except BaseException as error:
                    if self._startup_error is None:
                        self._startup_error = error
                    else:
                        self._startup_error.add_note(
                            f"Startup loop close also failed: {error!r}"
                        )
                finally:
                    self._startup_finished.set()

        self._thread = threading.Thread(target=_run_loop, daemon=True)
        try:
            self._thread.start()
            deadline = time.monotonic() + self._STARTUP_TIMEOUT_SECONDS
            while not self._startup_finished.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("BackgroundAsyncLoop startup timed out.")
                if not self._thread.is_alive():
                    # The worker may finish between the readiness check and
                    # is_alive(). Preserve its recorded original exception.
                    break
                self._startup_finished.wait(min(0.05, remaining))
            if self._startup_error is not None:
                raise self._startup_error
            with self._submitted_futures_lock:
                if not self._started.is_set() or not self.is_running:
                    raise RuntimeError(
                        "BackgroundAsyncLoop stopped while it was starting."
                    )
                self._accepting_submissions = True
        except BaseException as error:
            self._startup_aborted.set()
            try:
                self._stop_locked()
            except Exception as cleanup_error:
                # Retain live handles for the task's existing cleanup/isolation
                # checks. Never turn an unconfirmed shutdown into permission
                # to create another background thread on this bridge.
                error.add_note(f"Startup cleanup unconfirmed: {cleanup_error!r}")
            raise

    def stop(self) -> None:
        """Gracefully cancel pending work, then stop and close the loop.

        Adapter connection failures can leave a coroutine in a ``finally``
        block that is awaiting WebSocket cleanup.  Stopping the event loop
        first destroys that coroutine mid-cleanup, which in turn produces
        ``no running event loop`` and pending-task warnings.  Keep the loop
        alive until every pending task has received cancellation and finished
        its cleanup handlers.
        """
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        """Stop the loop while holding ``_lifecycle_lock``."""
        # Close the submission gate even if there is no loop yet or a
        # concurrent shutdown has just detached it.
        self._cancel_submitted_futures()
        self._startup_aborted.set()
        loop = self._loop
        thread = self._thread

        if loop is not None and loop.is_running() and self._started.is_set():
            try:
                # First unblock synchronous callers.  Cancelling only the
                # loop-side task is insufficient: the callback that propagates
                # its terminal state to ``Future.result()`` may otherwise be
                # queued behind ``loop.stop()``.
                active_cleanup = asyncio.run_coroutine_threadsafe(
                    self._wait_for_active_tasks(), loop
                )
                active_cleanup.result(timeout=5.0)

                shutdown = asyncio.run_coroutine_threadsafe(
                    self._cancel_pending_tasks(), loop
                )
                shutdown.result(timeout=5.0)
            except Exception:
                # Shutdown remains best-effort: stopping the loop is still
                # required if a third-party close operation does not return.
                pass
            finally:
                loop.call_soon_threadsafe(loop.stop)
        elif (
            loop is not None
            and not loop.is_closed()
            and not self._started.is_set()
            and thread is not None
            and thread.is_alive()
        ):
            # No submissions were admitted before readiness. Stop a loop
            # that might enter run_forever just after this check, without
            # scheduling shutdown coroutines onto a never-started loop.
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                if not loop.is_closed():
                    raise

        if (
            thread is not None
            and thread.ident is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=self._THREAD_JOIN_TIMEOUT_SECONDS)
        if thread is not None and thread.is_alive():
            raise RuntimeError("BackgroundAsyncLoop thread did not stop cleanly.")

        # A startup worker may have created a loop while we were joining it.
        # In particular, loop=None is not proof that no live worker remains.
        loop = self._loop
        if loop is not None and loop.is_running():
            raise RuntimeError("BackgroundAsyncLoop did not stop cleanly.")
        if loop is not None and any(
            not task.done() for task in asyncio.all_tasks(loop)
        ):
            # Stopping a loop is not the same as finishing its callbacks.
            # Do not report successful isolation with unfinished old work.
            raise RuntimeError("BackgroundAsyncLoop still owns unfinished tasks.")
        executor = getattr(loop, "_default_executor", None)
        if executor is not None and any(t.is_alive() for t in executor._threads):
            raise RuntimeError(
                "BackgroundAsyncLoop executor threads are still running."
            )
        if loop is not None and not loop.is_closed():
            loop.close()
        self._loop = None
        self._thread = None
        self._started.clear()
        self._startup_finished.clear()
        self._startup_aborted.clear()
        self._startup_error = None
        self._active_tasks.clear()
        with self._submitted_futures_lock:
            self._submitted_futures.clear()
            self._accepting_submissions = False

    @staticmethod
    async def _cancel_pending_tasks() -> None:
        """Cancel and await all tasks except this shutdown coroutine itself."""
        # ``run_coroutine_threadsafe`` may have created a task that has not
        # entered its coroutine body yet.  Cancelling such a task immediately
        # skips the coroutine's ``try/finally`` cleanup entirely.  Give newly
        # submitted work one event-loop turn to start before taking the
        # shutdown snapshot.
        await asyncio.sleep(0)
        current_task = asyncio.current_task()
        cancelling_tasks = [
            task
            for task in asyncio.all_tasks()
            if task is not current_task
            and not task.done()
            and (
                task.cancelling()
                if callable(getattr(task, "cancelling", None))
                else task.cancelled()
            )
        ]

        # Let tasks that were cancelled by ``run_coroutine`` finish their
        # cleanup first.  Their ``finally`` blocks may create or await a
        # WebSocket-close helper task; cancelling that helper here would
        # recreate the exact teardown race this class is meant to avoid.
        if cancelling_tasks:
            await asyncio.gather(*cancelling_tasks, return_exceptions=True)

        pending_tasks = [
            task
            for task in asyncio.all_tasks()
            if task is not current_task and not task.done()
        ]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        loop = asyncio.get_running_loop()
        await loop.shutdown_asyncgens()
        await loop.shutdown_default_executor(timeout=3.0)

    async def _run_tracked(self, coro: Any) -> T:
        """Run one submitted coroutine while retaining its loop-side task."""
        task = asyncio.current_task()
        assert task is not None
        self._active_tasks.add(task)
        try:
            return await coro
        finally:
            self._active_tasks.discard(task)

    async def _wait_for_active_tasks(self) -> None:
        """Wait for tracked tasks to finish cancellation cleanup.

        This coroutine itself is intentionally not tracked.  A timed-out
        ``run_coroutine`` cancels its outer concurrent future first; awaiting
        the underlying loop task here ensures its ``finally`` block, including
        WebSocket-close helper tasks awaited from that block, completes before
        control returns to the synchronous adapter.
        """
        # Give cross-thread ``Future.cancel()`` callbacks a chance to reach
        # their underlying asyncio tasks before taking the active-task
        # snapshot below.
        await asyncio.sleep(0)
        current_task = asyncio.current_task()
        active_tasks = [
            task
            for task in self._active_tasks
            if task is not current_task and not task.done()
        ]
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)

    def _untrack_submitted_future(self, future: Future[Any]) -> None:
        """Remove one completed synchronous waiter from the shared registry."""
        with self._submitted_futures_lock:
            self._submitted_futures.discard(future)

    def _cancel_submitted_futures(self) -> None:
        """Release callers blocked in ``Future.result()`` during shutdown."""
        with self._submitted_futures_lock:
            # Closing this gate and snapshotting waiters must be atomic with
            # ``run_coroutine`` submitting and registering a new future.
            self._accepting_submissions = False
            futures = tuple(self._submitted_futures)
        for future in futures:
            if not future.done():
                future.cancel()

    def run_coroutine(self, coro: Any, timeout: float = 30.0) -> T:
        """Schedule *coro* on the background loop and block until it completes.

        Args:
            coro: An awaitable to execute on the background loop.
            timeout: Maximum seconds to wait for the result.

        Returns:
            The value returned by *coro*.

        Raises:
            RuntimeError: If the background loop is not running.
            Exception: Any exception raised by *coro*.
        """
        with self._submitted_futures_lock:
            loop = self._loop
            if (
                not self._accepting_submissions
                or loop is None
                or not loop.is_running()
            ):
                if hasattr(coro, "close"):
                    coro.close()
                raise RuntimeError(
                    "BackgroundAsyncLoop is not running. Call start() first."
                )
            future = asyncio.run_coroutine_threadsafe(
                self._run_tracked(coro), loop
            )
            self._submitted_futures.add(future)
        future.add_done_callback(self._untrack_submitted_future)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError:
            # Do not let a timed-out operation keep running concurrently with
            # later ticks.  A ``concurrent.futures.Future`` becomes cancelled
            # before the underlying asyncio task has necessarily run its
            # ``finally`` block, so wait for the loop-side task explicitly.
            future.cancel()
            cleanup_coro = self._wait_for_active_tasks()
            try:
                cleanup = asyncio.run_coroutine_threadsafe(cleanup_coro, loop)
            except RuntimeError:
                # A concurrent ``stop()`` may already have closed this loop.
                # It owns task cleanup in that case; preserve the original
                # timeout instead of replacing it with an internal error.
                cleanup_coro.close()
            else:
                try:
                    cleanup.result(timeout=5.0)
                except (FutureTimeoutError, FutureCancelledError):
                    if not cleanup.done():
                        cleanup.cancel()
            raise
