"""Progress display for long runs: numbered stages with timings, and what is still left."""
import time


class Stages:
    """
    stages = Stages(["Prepare data", "Train"])
    stages.next()   # [1/2] Prepare data ...
    stages.next()   # closes stage 1 with its time, then opens stage 2
    stages.finish()
    """

    def __init__(self, names: list[str]):
        self.names, self.current, self.begin = names, -1, time.time()
        print("Plan: " + " > ".join(names), flush=True)

    def _close(self) -> None:
        if self.current >= 0:
            left = self.names[self.current + 1 :]
            print(f"      done in {clock(time.time() - self.started)} | left: {', '.join(left) or 'nothing'}", flush=True)

    def next(self) -> None:
        self._close()
        self.current += 1
        self.started = time.time()
        print(f"\n[{self.current + 1}/{len(self.names)}] {self.names[self.current]} ...", flush=True)

    def finish(self) -> None:
        self._close()
        print(f"\nAll {len(self.names)} stages finished in {clock(time.time() - self.begin)}", flush=True)


def clock(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"
