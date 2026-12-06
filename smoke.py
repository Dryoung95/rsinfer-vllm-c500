"""Check the policy change against a live vLLM /v1/completions server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from urllib.request import Request, urlopen

from rsinfer_vllm.policy import BASELINE, revision


POLICY = Path(__file__).with_name("short_prompt.py")
PROMPTS = [[42] * 96 + [44], [43] * 16 + [44]]


def command(*args: str, reject: bool = False):
    result = subprocess.run(
        [sys.executable, "-m", "rsinfer_vllm.policy", *args], capture_output=True, text=True, timeout=10,
    )
    if reject:
        assert result.returncode and "priority(999)" in result.stderr, result
        return result.stderr.strip()
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def request(url: str, model: str, prompt, limit: int, stream: bool):
    body = {
        "model": model, "prompt": prompt, "temperature": 0, "max_tokens": limit,
        "ignore_eos": True, "stream": stream, "logprobs": 0, "return_tokens_as_token_ids": True,
    }
    post = Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urlopen(post, timeout=60)


def completions(url: str, model: str, prompt, limit: int, started: Event | None = None) -> dict:
    tokens: dict[int, list[str]] = {}
    finished = {}
    with request(url, model, prompt, limit, stream=True) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            for choice in json.loads(data)["choices"]:
                index = choice["index"]
                logprobs = choice.get("logprobs")
                if logprobs and logprobs["tokens"]:
                    tokens.setdefault(index, []).extend(logprobs["tokens"])
                    if started is not None:
                        started.set()
                if choice["finish_reason"]:
                    finished[index] = choice["finish_reason"]
    assert finished == {index: "length" for index in tokens}, finished
    assert tokens and all(len(output) == limit for output in tokens.values()), tokens
    return tokens


def queued_pair(url: str, model: str, active: str, *change: str) -> dict:
    started = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        blocker = executor.submit(completions, url, model, "Count upwards:", 256, started)
        assert started.wait(15), "request did not begin streaming"
        before = command("status")
        assert before["revision"] == active, before
        staged = command(*change) if change else None
        if staged:
            pending = command("status")
            assert pending["revision"] == active and pending["desired_revision"] == staged["revision"], pending
        assert not blocker.done(), "request ended before the two prompts could queue"
        tokens = completions(url, model, PROMPTS, 12)
        blocker.result()
    after = command("status")
    assert after["revision"] == active and after["pid"] == before["pid"], after
    return {"order": list(tokens), "tokens": tokens, "applied": after}


def check_prefix_cache(url: str, model: str, pid: int) -> list[int]:
    generator = random.Random()
    prompt = [generator.randrange(1000, 20_000) for _ in range(161)]
    hits = []
    for change in ((), ("apply", "--source", str(POLICY)), ("rollback",)):
        staged = command(*change) if change else None
        with request(url, model, prompt, 4, stream=False) as response:
            details = json.load(response)["usage"].get("prompt_tokens_details") or {}
            hits.append(details.get("cached_tokens", 0))
        applied = command("status")
        assert applied["pid"] == pid and (not staged or applied["revision"] == staged["revision"]), applied
    assert hits[0] == 0 and hits[1] == hits[2] > 0, hits
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--check-prefix-cache", action="store_true")
    args = parser.parse_args()
    baseline = command("status")
    assert baseline["revision"] == baseline["desired_revision"] == revision(BASELINE), baseline
    preview = command("apply", "--source", str(POLICY), "--dry-run")
    assert preview["changed"] and command("status") == baseline
    with TemporaryDirectory() as directory:
        invalid = Path(directory) / "invalid.py"
        invalid.write_text("def priority(length):\n    return None if length == 999 else 0\n")
        rejected = command("apply", "--source", str(invalid), reject=True)
    assert command("status") == baseline

    url = args.url.rstrip("/")
    fcfs = queued_pair(url, args.model, baseline["revision"], "apply", "--source", str(POLICY))
    short = queued_pair(url, args.model, preview["revision"], "rollback")
    restored = queued_pair(url, args.model, baseline["revision"])
    assert [fcfs["order"], short["order"], restored["order"]] == [[0, 1], [1, 0], [0, 1]]
    assert fcfs["tokens"] == short["tokens"] == restored["tokens"]
    assert all(result["applied"]["pid"] == baseline["pid"] for result in (fcfs, short, restored))
    result = {
        "model": args.model, "scheduler_pid": baseline["pid"], "dry_run": preview,
        "rejected_policy": rejected, "fcfs": fcfs, "short_prompt_first": short, "rollback": restored,
        "same_greedy_tokens": True,
    }
    if args.check_prefix_cache:
        result["prefix_cache_hits"] = check_prefix_cache(url, args.model, baseline["pid"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
