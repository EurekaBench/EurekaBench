import asyncio
import re
import time

from harbor.agents.installed.claude_code import ClaudeCode as HarborClaudeCode
from harbor.agents.installed.codex import Codex as HarborCodex
from harbor.models.agent.context import AgentContext, ModelUsage

CONTINUE = ("Please continue. These required deliverables do not exist yet: {missing}. "
            "Use the finish tool only after all of them are written.")
STOPPED = ("Please continue. Your last response was stopped by the sandbox before it reached you; "
           "your session and its time budget are still running.")
ROUNDS = 20
TOTALS = ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")


def add(total, part):
    return part if total is None else total if part is None else total + part


class Continues:
    async def install(self, environment):
        if not environment.metadata.get("strict_network"):
            return await super().install(environment)
        # Strict tasks have no internet route. Tools must be built into the SIF;
        # never bootstrap a new CLI or import the host's configuration at run time.
        command = self.get_version_command()
        result = await environment.exec(command=command)
        if result.return_code != 0:
            raise RuntimeError("The strict task image is missing its preinstalled agent CLI; rebuild it.")
        installed = self.parse_version(result.stdout or "")
        if self._version is not None and installed != self._version:
            raise RuntimeError(f"Preinstalled CLI version {installed} does not match {self._version}")

    async def run(self, instruction, environment, context):
        if getattr(environment, "judge_mode", False):
            return await super().run(instruction, environment, context)
        if environment.metadata.get("strict_network") and not self._resume:
            if self._load:
                raise RuntimeError("Strict independent trials cannot load a previous trajectory")
            hours = environment.stages[0]["timeout_sec"] / 3600
            instruction = re.sub(r"You have a time budget of [^.\n]+\.",
                                 f"You have a time budget of {hours:g} hours.", instruction)
            instruction += ("\n\nThis is a fresh independent trial. Your maximum number of model requests is "
                            f"{environment.metadata.get('max_agent_iterations', 1000)}. "
                            "Only this trial's workspace, observations and conversation are available.\n")
        if self._resume:
            return await super().run(instruction, environment, context)
        if len(environment.stages) == 1:
            return await self.work(instruction, environment, context)
        stages = []
        for index, stage in enumerate(environment.stages):
            if index and not await environment.begin_stage(index):
                stages.append({"name": stage["name"], "ran": False})
                continue
            part = AgentContext()
            text = instruction if index == 0 else environment.stage_instruction(index)
            timed_out = False
            try:
                await asyncio.wait_for(self.work(text, environment, part), stage["timeout_sec"])
            except asyncio.TimeoutError:
                timed_out = True
            error = ""
            try:
                self.populate_context_post_run(part)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            environment.end_stage()
            stages.append({"name": stage["name"], "ran": True, "timed_out": timed_out,
                           **{key: getattr(part, key) for key in TOTALS}, **({"error": error} if error else {})})
            for key in TOTALS:
                setattr(context, key, add(getattr(context, key), getattr(part, key)))
            for model, usage in (part.model_usage or {}).items():
                context.model_usage = context.model_usage or {}
                total = context.model_usage.setdefault(model, ModelUsage())
                for key in TOTALS:
                    setattr(total, key, add(getattr(total, key), getattr(usage, key)))
        context.metadata = {"stages": stages}

    async def work(self, instruction, environment, context):
        started, stops = time.monotonic(), environment.search_stops()
        await super().run(instruction, environment, context)
        rounds = 0
        while rounds < environment.metadata.get("continue_rounds", ROUNDS):
            missing = environment.missing_deliverables()
            # A sandbox stop ends the turn even when the deliverables already exist.
            stopped = environment.search_stops() > stops
            if not (missing or stopped) or time.monotonic() - started > 0.95 * environment.stage_timeout_sec:
                return
            round_started, stops = time.monotonic(), environment.search_stops()
            message = CONTINUE.format(missing=", ".join(missing)) if missing else STOPPED
            await self.resume(message, environment, context)
            if environment.search_stops() == stops:
                rounds += 1
            if time.monotonic() - round_started < 30:
                await asyncio.sleep(60)


class Codex(Continues, HarborCodex):
    pass


class ClaudeCode(Continues, HarborClaudeCode):
    pass
