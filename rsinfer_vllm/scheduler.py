"""Apply a versioned admission policy through vLLM's V1 scheduler hook."""

import os
from importlib.metadata import version

from vllm.logger import init_logger
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request

from .policy import BASELINE, atomic_write, build_priorities, desired_policy, policy_lock, revision, run_directory


logger = init_logger("vllm.rsinfer_policy")


class ReloadableScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        installed_version = version("vllm")
        if installed_version.partition("+")[0] != "0.33.0":
            raise RuntimeError(f"ReloadableScheduler requires vLLM 0.33.0, found {installed_version}")
        super().__init__(*args, **kwargs)
        if self.scheduler_config.policy != "priority":
            raise ValueError("ReloadableScheduler requires --scheduling-policy priority")
        self._policy_directory = run_directory()
        self._seen_source = None
        with policy_lock(self._policy_directory):
            self._activate(BASELINE)
        self._refresh_policy()

    def _activate(self, source: str) -> None:
        priorities = build_priorities(source, self.max_model_len)
        identity = revision(source)
        atomic_write(
            self._policy_directory / "applied.json",
            {"revision": identity, "pid": os.getpid(), "max_model_len": self.max_model_len},
        )
        self._priorities = priorities
        self._seen_source = source
        logger.info("Applied scheduler policy %s in engine PID %s", identity[:12], os.getpid())

    def _refresh_policy(self) -> None:
        try:
            source = desired_policy(self._policy_directory)["source"]
            if source == self._seen_source:
                return
            with policy_lock(self._policy_directory):
                source = desired_policy(self._policy_directory)["source"]
                if source != self._seen_source:
                    self._seen_source = source
                    self._activate(source)
        except (Exception, SystemExit):
            logger.exception("Scheduler policy rejected, keeping the active revision")

    def add_request(self, request: Request) -> None:
        # Keep already queued and running requests on the same policy revision.
        if not self.requests:
            self._refresh_policy()
        prompt_length = request.num_prompt_tokens
        if request.priority == 0 and 0 <= prompt_length < len(self._priorities):
            request.priority = self._priorities[prompt_length]
        super().add_request(request)
