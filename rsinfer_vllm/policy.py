"""Local control commands for the vLLM scheduler policy experiment."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


BASELINE = "def priority(prompt_tokens: int) -> int:\n    return 0\n"


def run_directory() -> Path:
    return Path(os.environ["RSINFER_VLLM_RUN_DIR"]).resolve()


def revision(source: str) -> str:
    return sha256(source.encode()).hexdigest()


def build_priorities(source: str, max_length: int) -> tuple[int, ...]:
    """Evaluate a policy over the engine's entire supported prompt length range."""
    scope = {}
    exec(compile(source, "<scheduler policy>", "exec"), scope)
    score = scope.get("priority")
    if not callable(score):
        raise ValueError("define priority(prompt_tokens: int) -> int")
    priorities = []
    for length in range(max_length + 1):
        value = score(length)
        if type(value) is not int:
            raise ValueError(f"priority({length}) returned a value other than int")
        priorities.append(value)
    return tuple(priorities)


@contextmanager
def policy_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def desired_policy(directory: Path) -> dict:
    try:
        return json.loads((directory / "desired.json").read_text())
    except FileNotFoundError:
        return {"source": BASELINE, "previous": None}


def atomic_write(path: Path, value: dict) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def control(command: argparse.Namespace) -> dict:
    directory = run_directory()
    with policy_lock(directory):
        state = desired_policy(directory)
        current = state["source"]
        previous = state["previous"]
        applied = json.loads((directory / "applied.json").read_text())
        if command.action == "status":
            return {**applied, "desired_revision": revision(current)}

        if command.action == "rollback":
            if previous is None:
                raise ValueError("there is no previous policy")
            candidate, previous = previous, current
        else:
            candidate = command.source.read_text()
            if revision(current) == applied["revision"]:
                previous = current
        build_priorities(candidate, applied["max_model_len"])
        changed = candidate != current
        preview = getattr(command, "dry_run", False)
        if changed and not preview:
            atomic_write(directory / "desired.json", {"source": candidate, "previous": previous})
        return {
            "revision": revision(candidate),
            "applied_revision": applied["revision"],
            "changed": changed,
            "dry_run": preview,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("status")
    apply = subcommands.add_parser("apply")
    apply.add_argument("--source", type=Path, required=True)
    apply.add_argument("--dry-run", action="store_true")
    subcommands.add_parser("rollback")
    command = parser.parse_args()
    try:
        result = control(command)
    except (Exception, SystemExit) as error:
        parser.exit(1, f"policy update failed: {error}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
