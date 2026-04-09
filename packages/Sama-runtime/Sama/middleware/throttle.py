"""ThrottleMiddleware — adaptive frame-skipping under CPU or thermal pressure.

The middleware tracks CPU load and temperature via ``on_resource_update``.
When load is high it increases ``_skip_n`` (skip more frames); when load
drops it decreases ``_skip_n`` back toward zero.

Frame-skipping is done via ``should_skip(seq)``:

    skip when  seq % (skip_n + 1) != 0

This keeps every (skip_n + 1)-th frame and drops the rest, e.g.
``skip_n=1`` → keep every 2nd frame (50 % throughput).

No ``sleep()`` calls are made; the pipeline simply discards the message
before any inference work is done.

Usage example::

    from Sama.middleware.throttle import ThrottleMiddleware

    throttle = ThrottleMiddleware(
        cpu_high=75.0,
        cpu_low=50.0,
        temp_high=80.0,
        max_skip=4,
    )
    pipeline = Pipeline(nodes=[...], middleware=[throttle])
    pipeline.run()
"""

from __future__ import annotations

from Sama_models.schemas import ResourceSnapshot

from Sama.middleware.base import BaseMiddleware


class ThrottleMiddleware(BaseMiddleware):
    """Adaptive frame-skip middleware driven by CPU % and temperature.

    Usage example::

        throttle = ThrottleMiddleware(cpu_high=75.0, cpu_low=50.0, max_skip=4)
        pipeline = Pipeline(nodes=[...], middleware=[throttle])
    """

    def __init__(
        self,
        cpu_high: float = 80.0,
        cpu_low: float = 50.0,
        temp_high: float = 80.0,
        max_skip: int = 8,
    ) -> None:
        self._cpu_high = cpu_high
        self._cpu_low = cpu_low
        self._temp_high = temp_high
        self._max_skip = max_skip
        self._skip_n: int = 0

    @property
    def skip_n(self) -> int:
        """Current skip factor (read-only, for testing and inspection)."""
        return self._skip_n

    def should_skip(self, seq: int) -> bool:
        """Return True to skip frame *seq* when under load.

        Usage example::

            if throttle.should_skip(msg.seq):
                continue
        """
        if self._skip_n <= 0:
            return False
        return seq % (self._skip_n + 1) != 0

    def on_resource_update(self, snap: ResourceSnapshot) -> None:
        """Adjust skip factor based on CPU % and temperature.

        - Increases ``_skip_n`` when CPU > *cpu_high* OR temp > *temp_high*.
        - Decreases ``_skip_n`` when CPU < *cpu_low* AND temp is safe.

        Usage example::

            throttle.on_resource_update(snapshot)
        """
        cpu = snap.cpu_percent
        temp = snap.temperature_c
        over_limit = cpu > self._cpu_high or (temp > 0.0 and temp > self._temp_high)
        under_limit = cpu < self._cpu_low and (temp == 0.0 or temp < self._temp_high)

        if over_limit:
            self._skip_n = min(self._skip_n + 1, self._max_skip)
        elif under_limit:
            self._skip_n = max(self._skip_n - 1, 0)
