from collections.abc import Callable
from typing import Any

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools import ToolContext
from google.adk.tools.agent_tool import AgentTool
from pydantic import BaseModel, Field

from optichat.backend.agents.modeler.prompt import MODELER_PROMPT
from optichat.backend.agents.modeler.source import model_source
from optichat.backend.agents.modeler.tools import (
    modeler_tools,
    recording_created_versions,
)
from optichat.backend.agents.root.render_queries import render_created_solution
from optichat.backend.agents.root.tools import ChatVersions
from optichat.backend.config.llm import build_adk_model
from optichat.llm.models import ProfileConfig
from optichat.modeling.core.solvers import Solver

MODELER_NAME = "change_model"
"""The modeler's name, which is also the name of the tool root calls it with."""


class ChangeRequest(BaseModel):
    """What root hands the modeler: the change in words and the version."""

    request: str = Field(
        description=(
            "The change to make, in the user's own words and terms (e.g. "
            '"+10% of the calorie requirement", "force x[wheat] to 5"), with '
            "every value the user gave."
        )
    )
    version: str = Field(
        default="",
        description=(
            "The model version to change, as list_versions gives it (e.g. "
            '"v1"). Empty only when the chat has one version.'
        ),
    )


def create_modeler_agent(
    profile: ProfileConfig,
    versions: ChatVersions,
    solver: Solver,
) -> Agent:
    """The modeler of `profile`: the modeling specialist that makes every
    change to the model (S14), on the model of the profile's `modeler_agent`.

    Root calls it as its tool `change_model` (an ADK AgentTool) with a
    ChangeRequest. Its tools, `list_components` and `get_component`, read
    `versions` as root's do; `try_code` runs code on a scratch copy of one of
    them without saving it, at most 10 trials per request; `make_code_change`
    changes one of them with code, solves it with `solver`, the solver of the
    run's message, and saves the result as a new version: one version per
    request, at most 3 failed attempts, and none after a version no other call
    can fix (it took too long or its process died). Its answer, the text
    make_code_change returned or why no version was created, is what root gets;
    root's tool (ChangeModelTool) appends the solution of a created version.

    Its instruction is MODELER_PROMPT followed by the source of the model the
    chat loaded, the files in `versions.model_dir` (S15), read on its first
    request; without them, MODELER_PROMPT alone. It is an instruction provider,
    so ADK does not fill `{name}` placeholders in it: the source's braces reach
    the model as written.
    """
    return Agent(
        name=MODELER_NAME,
        model=build_adk_model(profile.modeler_agent),
        tools=[*modeler_tools(versions, solver)],
        input_schema=ChangeRequest,
        description=(
            "Changes a version of the model and solves it again, saving the "
            "result as a new version (v1, v2, ...) created from it; the parent "
            "never changes. Use it for every change of the model: what-if "
            "(a new value, an amount or a percentage of a parameter entry, a new "
            "bound of a variable), why-not (force a decision: fix a variable at "
            "the value the user asks about), unfixing a variable fixed earlier, "
            "and a fix the user chose for an infeasible version. Give the "
            "change in the user's words, with every value they gave: it reads "
            "the current values and computes the new ones itself. It answers "
            "with the new version's name, its parent, the changes as applied, "
            "warnings to pass on to the user, how solving ended and the "
            "objective with its change from the parent; or, when it created no "
            "version, why (an error, or what is missing from the request: ask "
            "the user for it). Solving may take a while."
        ),
        instruction=_instruction_with_source(versions, MODELER_PROMPT),
    )


class ChangeModelTool(AgentTool):
    """Root's tool `change_model`: the modeler as an ADK AgentTool, with the
    AgentTool's name, input schema, description and nested run, whose answer
    ends with the solution of each version the modeler created during the call
    (S21): render_created_solution of what make_code_change recorded, appended here
    rather than retyped by the modeler, whose output tokens are the slow part.
    Without a created version, the modeler's answer as it is."""

    async def run_async(
        self, *, args: dict[str, Any], tool_context: ToolContext
    ) -> Any:
        with recording_created_versions() as created:
            answer = await super().run_async(args=args, tool_context=tool_context)
        if not created or not isinstance(answer, str):
            return answer
        solutions = "\n".join(
            render_created_solution(
                version.name, version.structure, version.parent_name, version.parent
            )
            for version in created
        )
        return f"{answer.rstrip()}\n\n{solutions}"


def create_change_model_tool(
    profile: ProfileConfig, versions: ChatVersions, solver: Solver
) -> ChangeModelTool:
    """Root's tool `change_model`: the modeler of create_modeler_agent, whose
    answer ends with the solution of the version it created."""
    return ChangeModelTool(agent=create_modeler_agent(profile, versions, solver))


def _instruction_with_source(
    versions: ChatVersions, prompt: str
) -> Callable[[ReadonlyContext], str]:
    """The modeler's instruction provider: `prompt` with the model's source,
    read once, on the first request of the agent (built for each run)."""
    source: list[str] = []

    def instruction(context: ReadonlyContext) -> str:
        if not source:
            source.append(model_source(versions.model_dir, versions.base_version))
        return prompt + source[0]

    return instruction
