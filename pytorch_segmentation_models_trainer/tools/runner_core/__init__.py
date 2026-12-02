"""Shared persistence, process isolation and tabular output for experiment runners."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


class RunStateStore:
    """Persist a runner's existing JSON schema at its configured state path."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        """Return the last published JSON state."""
        return json.loads(self.path.read_text())

    def save(self, state):
        """Atomically replace the state document after serialization completes."""
        serialized = json.dumps(state, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as stream:
            stream.write(serialized)
        Path(stream.name).replace(self.path)

    @staticmethod
    def overwrite(value, key_type):
        """Return True for all runs or a typed set of keys to repeat."""
        return True if value is True else {key_type(item) for item in value or []}


def run_isolated(context, worker, args):
    """Launch a worker with its argument tuple and return its process exit code."""
    process = context.Process(target=worker, args=args)
    process.start()
    process.join()
    return process.exitcode


class SummaryWriter:
    """Write ordered result records with a caller-defined CSV schema."""

    @staticmethod
    def write(path, columns, rows):
        """Write the header and rows to the requested CSV path."""
        with open(path, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
