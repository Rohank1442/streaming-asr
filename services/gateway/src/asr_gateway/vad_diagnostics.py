"""Aggregate opt-in VAD timings on the event loop without retaining per-frame records."""


class VadDiagnostics:
    """Keep one bounded window; thread-local timing handoffs are aggregated after await."""

    def __init__(self) -> None:
        self.enabled = False
        self.count = 0
        self.totals = [0.0] * 4
        self.maxima = [0.0] * 4

    def observe(self, timings: list[float], resumed_at: float) -> None:
        """Measure submission/start/end/resume and executor-thread CPU consumption."""
        if not self.enabled:
            return
        values = (
            timings[1] - timings[0],
            timings[2] - timings[1],
            timings[4] - timings[3],
            resumed_at - timings[2],
        )
        self.count += 1
        for index, value in enumerate(values):
            value = max(0.0, value)
            self.totals[index] += value
            self.maxima[index] = max(self.maxima[index], value)

    def take(self) -> dict[str, int | float]:
        """Return interval means/maxima, then reset; zero frames means no observations."""
        result: dict[str, int | float] = {"completed_frames": self.count}
        for index, name in enumerate(("executor_wait", "execution_wall", "thread_cpu", "resume")):
            result[f"{name}_mean_ms"] = self.totals[index] * 1000 / max(1, self.count)
            result[f"{name}_max_ms"] = self.maxima[index] * 1000
        self.count = 0
        self.totals = [0.0] * 4
        self.maxima = [0.0] * 4
        return result
