from abc import ABC


class BaseRecorder(ABC):
    def __init__(self, root_pid=None, pid=None, args=None):
        self.root_pid = root_pid
        self.pid = pid
        self.args = args

    # The watcher observes the target and, of its descendants, only those a
    # recorder asks for. Each undecided descendant is offered to every
    # recorder class in play until one of them answers: a process that any
    # class excludes is never observed; else one that any class observes gets
    # the per-process recorders. Both read what they need about the process
    # themselves, so they see it as it is now, after an exec.

    @classmethod
    def observes(cls, pid: int) -> bool:
        """Whether descendant `pid` holds something this recorder reads."""
        return False

    @classmethod
    def excludes(cls, pid: int) -> bool:
        """Whether descendant `pid` must never be observed. Wins over
        `observes`."""
        return False

    def on_child_terminated(self, pid: int) -> None:
        """A descendant of the target has ended, observed or not. Called on
        the run-wide recorders, from the process monitor's thread."""
        pass

    def setup(self):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def shutdown(self):
        pass

    def on_tick(self):
        pass

    def finalize(self):
        pass
