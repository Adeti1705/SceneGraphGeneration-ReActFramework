import copy
import json
import math
import re
import yaml
from pathlib import Path
from typing import List

from decord import VideoReader

from .agent import BaseAgent, extract_actions_from_text, normalize_action_parameters
from .core import Action, Observation, Trajectory, TrajectoryStep
from .tools import SCENEGRAPH_TOOL_REGISTRY
from .utils import (
    call_llm_api,
    convert_to_free_form_text_representation,
    drain_recorded_calls,
    get_message_content,
    load_subtitles,
    start_call_recording,
    stop_call_recording,
)


CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"

def load_scenegraph_prompts():
    prompt_path = CONFIG_DIR / "prompts_scenegraph.yaml"
    if prompt_path.exists():
        with open(prompt_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


class SceneGraphAgent(BaseAgent):
    def __init__(
        self,
        config: dict,
        video_path: str,
        subtitle_path: str = None,
        output_dir: str = "./output/scenegraph",
        tools: list = None,
        verbose: bool = False,
    ):
        super().__init__()
        self.config = config
        self.config.setdefault("scenegraph_skim_base", 4)
        self.config.setdefault("scenegraph_focus_base", 4)
        self.video_path = video_path
        self.vr = VideoReader(video_path)
        self.frame_count = len(self.vr)
        if self.frame_count == 0:
            raise ValueError(f"Video contains no frames: {video_path}")
        self.source_fps = float(self.vr.get_avg_fps())
        if not math.isfinite(self.source_fps) or self.source_fps <= 0:
            raise ValueError(f"Video has invalid source FPS {self.source_fps!r}: {video_path}")
        self.video_id = Path(video_path).stem
        self.tool_registry = SCENEGRAPH_TOOL_REGISTRY
        tool_names = (tools or ["overview", "skim", "focus"]) + ["answer"]
        self.tools = self.tool_registry.resolve_tools(tool_names)
        self.output_dir = output_dir
        self.verbose = verbose

        exact_duration = self.frame_count / self.source_fps
        self.duration = round(exact_duration, 2)
        annotation_fps = float(config.get("scenegraph_fps", 5))
        if not math.isfinite(annotation_fps) or annotation_fps <= 0:
            raise ValueError("scenegraph_fps must be a finite number greater than zero")
        height, width = self.vr[0].asnumpy().shape[:2]
        self.video_meta = {
            "height": height,
            "width": width,
            "fps": annotation_fps,
            "duration": self.duration,
            "num_frames": round(exact_duration * annotation_fps),
        }
        self.subtitles = load_subtitles(subtitle_path)

        # Prompts
        sg_prompts = load_scenegraph_prompts()
        self.system_prompt_template = sg_prompts.get("SCENEGRAPH_SYSTEM_PROMPT", "")

        # LLM config
        self.model_name = config["model_name"]
        self.api_base = config["api_base"]
        self.api_key = config["api_key"]
        self.api_version = config.get("api_version")
        self.max_steps = config.get("max_steps", 10)
        self.pure_react = bool(config.get("pure_react", False))
        self.entity_anchored = bool(config.get("entity_anchored", False))
        if self.max_steps < 3 and not self.pure_react:
            raise ValueError("max_steps must be at least three for overview, skim, and answer")
        self.max_tokens = config.get("max_tokens", 4096)
        self.reasoning_effort = config.get("reasoning_effort")
        self.seed = config.get("seed", 42)
        self.temperature = config.get("temperature", 0.2)

        self.messages = self.construct_initial_messages()
        self.trajectory_steps: List[TrajectoryStep] = []
        self.anchored_objects: List[dict] = []
        self.answer_log: dict = {}
        self.log_errors: List[dict] = []
        self.forced_answer_last_step: bool = False

        # ---- Harness base (B1-B4) and switches. Off unless --harness_base is given, so the
        # agent behaves exactly like before for reference runs.
        self.harness_base = bool(config.get("harness_base", False))
        self.focus_fix = self.harness_base and bool(config.get("focus_fix", True))
        self.reply_memory = self.harness_base and bool(config.get("reply_memory", True))
        self.name_mapping = self.harness_base and bool(config.get("name_mapping", True))
        self.answer_guard = self.harness_base and bool(config.get("answer_guard", True))
        self.output_rules = bool(config.get("output_rules", False))
        self.frame_select = (config.get("frame_select") or "uniform").strip().lower()
        if self.focus_fix:
            self.config["scenegraph_focus_max_seconds"] = float(config.get("harness_focus_max_seconds", 8.0))
            self.config.setdefault("scenegraph_focus_fps", 2.0)
        self.max_focus_checks = int(config.get("harness_max_focus_checks", 3))
        if self.harness_base or self.answer_guard:
            self.config["log_reply_triplets"] = True  # ledger needs the reply triplets
        self.frame_scan = None
        if self.frame_select in ("scout", "learned"):
            from .harness.frames import scan_video
            self.frame_scan = scan_video(self.vr, self.config)
        self.ledger = None
        self.harness_log: dict = {}

    def _new_ledger(self):
        from .harness.ledger import Ledger
        from .tools.scenegraph_tools import _flatten_object_categories
        vocab_mode = str(self.config.get("vocab_mode", "reference")).strip().lower()
        objs = [] if vocab_mode == "none" else _flatten_object_categories(
            self.config.get("scenegraph_object_categories", {})
        )
        preds = [] if vocab_mode == "none" else list(self.config.get("scenegraph_predicates", []) or [])
        return Ledger(objs, preds, duration=self.duration, map_names=self.name_mapping)

    def reset(self):
        super().reset()
        self.trajectory_steps = []
        self.anchored_objects = []
        self.answer_log = {}
        self.log_errors = []
        self.forced_answer_last_step = False
        self.ledger = self._new_ledger()
        self.harness_log = {
            "settings": {
                "harness_base": self.harness_base,
                "focus_fix": self.focus_fix,
                "reply_memory": self.reply_memory,
                "name_mapping": self.name_mapping,
                "answer_guard": self.answer_guard,
                "output_rules": self.output_rules,
                "entity_anchored": self.entity_anchored,
                "frame_select": self.frame_select,
                "frame_budget": self.config.get("frame_budget", "matched"),
                "frame_sampling_factor": self.config.get("frame_sampling_factor", 1),
                "focus_max_seconds": self.config.get("scenegraph_focus_max_seconds", 4.0),
                "system_prompt_chars": len(self.system_prompt_template or ""),
            },
            "focus_checks": 0,
            "answer_gate_refusals": [],
            "focus_limit_refusals": 0,
            "to_verify_shown": [],
            "name_mapping_call": None,
            "answer_guard": None,
            "frames_sent": 0,
            "frame_scan": (self.frame_scan or {}).get("summary") if self.frame_scan else None,
        }

    def construct_initial_messages(self) -> List[dict]:
        return [{"role": "system", "content": self.system_prompt_template}]

    def __parse_actions(self, thought: str) -> List[Action]:
        actions = []
        valid_tools = set(self.tool_registry.tools.keys())
        valid_tools.add("answer")

        if not thought:
            thought = "Extract scene graph entities and relationships by running the overview tool."

        # Collapse repetitive patterns in thought (e.g. "Tool: skim\nTool: skim...")
        clean_thought = re.sub(r"([^\n]+\n)(?:\s*\1)+", r"\1", thought).strip()

        # 1. Parse from thought text
        for action in extract_actions_from_text(clean_thought, valid_tools):
            # Overview and answer take no parameters from LLM call
            if action.function_name in ("overview", "answer"):
                action.parameters.clear()
            # Fill in sensible defaults if the model called skim/focus without parameters
            elif action.function_name == "skim":
                action.parameters.setdefault("start_time", 0.0)
                action.parameters.setdefault("end_time", self.duration)
                action.parameters.setdefault(
                    "query", "Find all visually supported relationships and newly appearing objects in this interval."
                )
            elif action.function_name == "focus":
                action.parameters.setdefault("start_time", 0.0)
                action.parameters.setdefault(
                    "end_time",
                    min(float(self.config.get("scenegraph_focus_max_seconds", 4.0)), self.duration),
                )
                action.parameters.setdefault(
                    "query", "Verify precise spatial predicate, contact interaction, and boundary timestamps."
                )
            if normalize_action_parameters(action, self.tool_registry):
                actions.append(action)

        if actions:
            return actions[:1]

        # 2. Try LLM tool completion
        try:
            response = call_llm_api(
                messages=[
                    {
                        "role": "user",
                        "content": f"Please call the appropriate tool(s) based on the following thought:\n{clean_thought}",
                    }
                ],
                model_name=self.model_name,
                api_base=self.api_base,
                api_key=self.api_key,
                api_version=self.api_version,
                max_tokens=min(self.max_tokens, 1024) if "qwen" in str(self.model_name).lower() else self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                seed=self.seed,
                tool_choice="required",
                tools=self.tools,
                temperature=self.temperature,
            )

            msg_obj = response.choices[0].message if (response and getattr(response, "choices", None)) else None
            tool_calls = getattr(msg_obj, "tool_calls", None)
            if tool_calls is None and msg_obj is not None:
                if isinstance(msg_obj, dict):
                    tool_calls = msg_obj.get("tool_calls", [])
                elif hasattr(msg_obj, "json"):
                    try:
                        raw_j = msg_obj.json()
                        m_dict = json.loads(raw_j) if isinstance(raw_j, str) else raw_j
                        tool_calls = m_dict.get("tool_calls", [])
                    except Exception:
                        tool_calls = []
            if tool_calls is None:
                tool_calls = []

            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    func_data = tool_call.get("function", {})
                    function_name = func_data.get("name")
                    raw_args = func_data.get("arguments", "{}")
                    function_id = tool_call.get("id")
                else:
                    func_data = getattr(tool_call, "function", None)
                    function_name = getattr(func_data, "name", None) if func_data else None
                    raw_args = getattr(func_data, "arguments", "{}") if func_data else "{}"
                    function_id = getattr(tool_call, "id", None)

                parameters = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                if self.tool_registry.has_tool(function_name):
                    action = Action(
                        function_name=function_name,
                        parameters=parameters,
                        function_id=function_id or f"{function_name}:0",
                    )
                    if normalize_action_parameters(action, self.tool_registry):
                        actions.append(action)

            if not actions and msg_obj:
                raw_text = get_message_content(response)
                actions = [
                    action
                    for action in extract_actions_from_text(raw_text, valid_tools)
                    if normalize_action_parameters(action, self.tool_registry)
                ]

        except Exception as e:
            err_msg = str(e)
            actions = extract_actions_from_text(err_msg, valid_tools)

        return actions[:1]

    def __fallback_action(self) -> tuple[Action, str]:
        executed_tools = {step.action.function_name for step in self.trajectory_steps}
        if "overview" not in executed_tools:
            action = Action(function_name="overview", parameters={}, function_id="overview:0")
            thought = "Fallback: no valid tool call was extracted, so run overview to inventory the video."
        elif "skim" not in executed_tools:
            action = Action(
                function_name="skim",
                parameters={
                    "start_time": 0.0,
                    "end_time": self.duration,
                    "query": "Extract active relationship triplets across the video",
                },
                function_id="skim:0",
            )
            thought = "Fallback: no valid tool call was extracted, so skim the full video for relationships."
        elif "focus" not in executed_tools:
            action = Action(
                function_name="focus",
                parameters={
                    "start_time": 0.0,
                    "end_time": min(4.0, self.duration),
                    "query": "Verify a visually supported relationship in this short clip",
                },
                function_id="focus:0",
            )
            thought = "Fallback: no valid tool call was extracted, so focus on an initial short clip."
        else:
            action = Action(function_name="answer", parameters={}, function_id="answer:0")
            thought = "Fallback: no valid tool call was extracted, so finalize from the available observations."
        return action, thought

    # ------------------------------------------------------------------ B1 focus fix
    def _focus_fix_step_instruction(self, step: int) -> str:
        focus_max = float(self.config.get("scenegraph_focus_max_seconds", 8.0))
        left = max(0, self.max_focus_checks - self.harness_log["focus_checks"])
        lines = [
            f"Step [{step + 1} / {self.max_steps}]: Video duration is {self.duration:.1f}s. Review all observations gathered so far.",
            "Plan your next step using ReAct reasoning.",
            "Format your response as:",
            "THOUGHT: <1-2 sentences on what you have observed and what gap needs to be explored next>",
            "ACTION: tool_call('<tool_name>', param1=val1, ...)",
            "",
            "Available actions:",
            "- tool_call('overview')  [inventory all entities and major phases]",
            f"- tool_call('skim', start_time=<float>, end_time=<float>, query='<string>')  [interval > 4s, within 0.0s to {self.duration:.1f}s]",
            f"- tool_call('focus', start_time=<float>, end_time=<float>, query='<string>')  [clip <= {focus_max:.0f}s, 2 frames per second; "
            "use it to confirm short actions (picking, putting, opening, touching, ...) and their exact start and end times; "
            f"{left} focus check(s) left]",
            "- tool_call('answer')  [call when the whole video is covered and the 'to verify' list below is empty or checked]",
            "Short actions are often missed by skim and their times are often wrong; the very first and last seconds of the video also need coverage.",
        ]
        todo = self.ledger.to_verify(max_items=3) if (self.ledger is not None and left > 0) else []
        if todo:
            self.harness_log["to_verify_shown"].append({"step": step + 1, "items": todo})
            lines.append("")
            lines.append("To verify (from the tool replies so far; good targets for focus):")
            for t in todo:
                s, p, o = t["triplet"]
                lines.append(f"- {s} {p} {o}: {t['reason']}; suggested window {t['window'][0]:.1f}s to {t['window'][1]:.1f}s")
        lines.append("Output EXACTLY ONE ACTION.")
        return "\n".join(lines)

    def _focus_fix_gate(self, step: int, action: Action):
        """Return a refusal message, or None to let the action run.

        - answer is refused ONCE per video when items are still to verify, focus checks are
          left, and at least two steps remain before the forced answer.
        - focus beyond the per-video limit is refused (cost cap)."""
        name = action.function_name
        if name == "focus" and self.harness_log["focus_checks"] >= self.max_focus_checks:
            self.harness_log["focus_limit_refusals"] += 1
            return (
                f"Focus limit reached ({self.max_focus_checks} checks per video). "
                "Call skim for an uncovered interval or call answer."
            )
        if name != "answer" or self.harness_log["answer_gate_refusals"]:
            return None
        if self.harness_log["focus_checks"] >= self.max_focus_checks or step >= self.max_steps - 2:
            return None
        todo = self.ledger.to_verify(max_items=3) if self.ledger is not None else []
        if not todo:
            return None
        self.harness_log["answer_gate_refusals"].append({"step": step + 1, "items": todo})
        items = "\n".join(
            f"- {t['triplet'][0]} {t['triplet'][1]} {t['triplet'][2]}: {t['reason']}; window {t['window'][0]:.1f}s to {t['window'][1]:.1f}s"
            for t in todo
        )
        return (
            "Not yet: these relations are still unverified (unknown or short times). "
            "Check the most important one with focus first, then answer.\n" + items
        )

    def __scheduled_action(self, step: int) -> Action | None:
        if self.pure_react:
            # Pure ReAct mode: the agent has full autonomy over all steps.
            # Only enforce answer on the final step as a safety net.
            if step == self.max_steps - 1:
                return Action(function_name="answer", parameters={}, function_id="answer:0")
            return None

        if self.max_steps == 1:
            return Action(function_name="answer", parameters={}, function_id="answer:0")
        if step == 0:
            return Action(function_name="overview", parameters={}, function_id="overview:0")
        if step == self.max_steps - 1:
            return Action(function_name="answer", parameters={}, function_id="answer:0")

        refinement_slots = 1 if self.max_steps >= 4 else 0
        coverage_bins = self.max_steps - 2 - refinement_slots
        if coverage_bins > 0 and 1 <= step <= coverage_bins:
            bin_index = step - 1
            start_time = self.duration * bin_index / coverage_bins
            end_time = self.duration * (bin_index + 1) / coverage_bins
            vocab_mode = (self.config.get("vocab_mode") or "reference").strip().lower()
            if vocab_mode == "none":
                pred_hint = "Use the most precise, concise lowercase predicate phrase."
            elif vocab_mode == "closed":
                pred_hint = "Use the most precise predicate strictly from the allowed predicate list."
            else:
                pred_hint = "Use the most precise predicate from the reference list when accurate."
            return Action(
                function_name="skim",
                parameters={
                    "query": (
                        "Find all visually supported relationships and newly appearing objects in this interval. "
                        "Focus on human actions, object interactions, and primary support postures ('sitting on', 'standing on', 'holding', 'on'). "
                        f"{pred_hint} Report conservative relation start/end seconds."
                    ),
                    "start_time": start_time,
                    "end_time": end_time,
                },
                function_id=f"skim:coverage:{bin_index}",
            )
        return None

    def __exec_action(self, action: Action, log_meta: dict = None, answer_log: dict = None) -> str:
        function_name = getattr(action, "function_name", None) if action else None
        parameters = getattr(action, "parameters", {}) if action else {}

        if function_name == "answer":
            parameters = {
                "messages": self.messages,
                "video_id": self.video_id,
                "meta": self.video_meta,
                "object_categories": self.config.get("scenegraph_object_categories", {}),
                "predicates": self.config.get("scenegraph_predicates", []),
                "anchored_objects": self.anchored_objects if self.entity_anchored else None,
                "_answer_log": answer_log,
                "_ledger": self.ledger if (self.reply_memory or self.name_mapping or self.answer_guard) else None,
                "_ledger_in_prompt": self.reply_memory,
                "_name_mapping": self.name_mapping,
                "_answer_guard": self.answer_guard,
                "_output_rules": self.output_rules,
            }
        else:
            parameters.update({"vr": self.vr, "subtitles": self.subtitles, "_log_meta": log_meta})
            if self.frame_scan is not None and function_name in ("overview", "skim"):
                parameters["_frame_scan"] = self.frame_scan

        if self.tool_registry.has_tool(function_name):
            outcome = self.tool_registry.get_function(function_name)(
                config=self.config, parameters=parameters
            )
            if outcome is None:
                outcome = "Tool execution failed."
            return outcome
        raise ValueError(f"Invalid function name: {function_name}")

    def run(self, query_instruction: str = "Generate a complete spatio-temporal scene graph for this video.") -> Trajectory:
        self.reset()
        self.question = query_instruction
        subtitles_str = convert_to_free_form_text_representation(self.subtitles, content_type="subtitle")

        self.messages.append(
            {
                "role": "user",
                "content": (
                    f"Video Duration: {self.duration:.01f}s\n"
                    f"Annotation FPS: {self.video_meta['fps']}\n"
                    f"Annotation Frame Count: {self.video_meta['num_frames']}\n\n"
                    f"Video Subtitles:\n{subtitles_str}\n\n"
                    f"Task Goal:\n{query_instruction}"
                ),
            }
        )

        if self.verbose:
            print("========================================")
            print(f"SceneGraph Agent | Video: {self.video_id} ({self.duration:.1f}s)")
            print("========================================")

        start_call_recording()
        try:
            for step in range(self.max_steps):
                drain_recorded_calls()
                scheduled_action = self.__scheduled_action(step)
                if self.pure_react:
                    if scheduled_action is not None and scheduled_action.function_name == "answer":
                        step_instruction = (
                            f"Step [{step + 1} / {self.max_steps}] FINAL STEP: "
                            "You have reached the maximum step limit. Consolidate all prior visual observations and call `answer` now to construct the complete spatio-temporal scene graph."
                        )
                    elif self.focus_fix:
                        step_instruction = self._focus_fix_step_instruction(step)
                    else:
                        step_instruction = (
                            f"Step [{step + 1} / {self.max_steps}]: "
                            f"Video duration is {self.duration:.1f}s. Review all observations gathered so far.\n"
                            "Plan your next step using ReAct reasoning.\n"
                            "Format your response as:\n"
                            "THOUGHT: <1-2 sentences on what you have observed and what gap needs to be explored next>\n"
                            "ACTION: tool_call('<tool_name>', param1=val1, ...)\n\n"
                            "Available actions:\n"
                            "- tool_call('overview')  [inventory all entities and major phases]\n"
                            f"- tool_call('skim', start_time=<float>, end_time=<float>, query='<string>')  [interval > 4s, within 0.0s to {self.duration:.1f}s]\n"
                            f"- tool_call('focus', start_time=<float>, end_time=<float>, query='<string>')  [short clip <= 4s]\n"
                            "- tool_call('answer')  [call as soon as you have gathered sufficient visual evidence to submit the final Scene Graph]\n"
                            "Output EXACTLY ONE ACTION."
                        )
                else:
                    step_instruction = (
                        f"Step [{step + 1} / {self.max_steps}]: "
                        "Plan the next action to extract entities, relationships, or construct the final Scene Graph. "
                        "Choose ONE tool: `overview`, `skim`, `focus`, or `answer`."
                    )
                    if scheduled_action is not None:
                        step_instruction += f" Follow the required coverage action: {scheduled_action.function_name} {scheduled_action.parameters}."
                    else:
                        step_instruction += (
                            " Refinement step: review prior observations, pick the relationship whose temporal bounds are least certain (or a transient action that may have been missed), and call `focus` on its interval to verify the predicate and sharpen its start/end seconds. If all bounds are already verified, call `answer`."
                        )

                if self.entity_anchored and self.anchored_objects:
                    catalog_lines = "\n".join(
                        [
                            f"  - ID {o['object_id']}: {o['category']}" + (f" ({o['desc']})" if o.get("desc") else "")
                            for o in self.anchored_objects
                        ]
                    )
                    step_instruction += (
                        f"\n\nConfirmed Entity Inventory (Active Catalog):\n{catalog_lines}\n"
                        "Focus your observations on finding interactions BETWEEN these confirmed IDs."
                    )

                self.messages.append(
                    {
                        "role": "user",
                        "content": step_instruction,
                    }
                )

                executed_tools = [s.action.function_name for s in self.trajectory_steps]
                if scheduled_action is not None:
                    if scheduled_action.function_name == "skim":
                        thought = (
                            "Required coverage scan: inspect the full interval "
                            f"{scheduled_action.parameters['start_time']:.2f}s to "
                            f"{scheduled_action.parameters['end_time']:.2f}s before finalizing."
                        )
                    else:
                        thought = f"Required coverage action: call `{scheduled_action.function_name}`."
                else:
                    response = call_llm_api(
                        messages=self.messages,
                        model_name=self.model_name,
                        api_base=self.api_base,
                        api_key=self.api_key,
                        api_version=self.api_version,
                        max_tokens=min(self.max_tokens, 1024) if "qwen" in str(self.model_name).lower() else self.max_tokens,
                        reasoning_effort=self.reasoning_effort,
                        seed=self.seed,
                        temperature=self.temperature,
                        _purpose="planner",
                    )
                    thought = get_message_content(response)

                if not thought and scheduled_action is None:
                    if "overview" not in executed_tools:
                        thought = "I will call `overview` to build the global entity inventory."
                    elif "skim" not in executed_tools:
                        thought = f"I will call `skim` to scan from 0.0s to {self.duration:.1f}s for relationship triplets."
                    elif "focus" not in executed_tools:
                        thought = "I will call `focus` to verify fine-grained contact predicates."
                    else:
                        thought = "I will call `answer` to consolidate the final spatio-temporal scene graph JSON."

                self.messages.append({"role": "assistant", "content": thought})

                if self.verbose:
                    print(f"[STEP {step+1} / {self.max_steps}] THOUGHT\n{thought}\n" + "-"*40)

                step_forced = False
                if scheduled_action is not None:
                    actions = [scheduled_action]
                    step_forced = True
                else:
                    actions = self.__parse_actions(thought)
                    if not actions:
                        action, thought = self.__fallback_action()
                        self.messages[-1]["content"] = thought
                        actions = [action]
                        step_forced = True

                if self.focus_fix and not step_forced and actions:
                    refusal = self._focus_fix_gate(step, actions[0])
                    if refusal is not None:
                        # The gate refuses this action: no tool runs, the planner gets the reason.
                        self.messages.append({"role": "user", "content": refusal})
                        if self.verbose:
                            print(f"[STEP {step+1} / {self.max_steps}] HARNESS GATE\n{refusal}\n" + "-"*40)
                        self.trajectory_steps.append(
                            TrajectoryStep(
                                step_id=step + 1,
                                thought=thought,
                                action=actions[0],
                                observation=Observation(action=actions[0], outcome=refusal),
                                extra={"forced": False, "harness_refused": True, "model_calls": drain_recorded_calls()},
                            )
                        )
                        continue

                if self.verbose:
                    print(f"[STEP {step+1} / {self.max_steps}] ACTIONS\n{[str(a) for a in actions]}\n" + "-"*40)

                if len(actions) != 0 and actions[0].function_name != "answer":
                    self.messages[-1]["tool_calls"] = [
                        {
                            "id": action.function_id,
                            "type": "function",
                            "function": {
                                "name": action.function_name,
                                "arguments": json.dumps(action.parameters),
                            },
                        }
                        for action in actions
                    ]

                for action in actions:
                    tool_log_meta = {}
                    ans_log = {} if action.function_name == "answer" else None
                    if action.function_name == "answer" and self.name_mapping and self.ledger is not None:
                        from .harness.ledger import resolve_unmapped
                        self.harness_log["name_mapping_call"] = resolve_unmapped(
                            self.ledger, self.config, call_llm_api, get_message_content
                        )
                    try:
                        outcome = self.__exec_action(action, log_meta=tool_log_meta, answer_log=ans_log)
                    except Exception as e:
                        outcome = f"Tool execution error: {e}"
                        if isinstance(ans_log, dict) and not ans_log.get("error"):
                            ans_log["error"] = str(e)

                    if action.function_name == "answer" and isinstance(ans_log, dict):
                        self.answer_log = ans_log
                        if step_forced and step == self.max_steps - 1:
                            self.forced_answer_last_step = True

                    if self.verbose:
                        print(f"[STEP {step+1} / {self.max_steps}] OBSERVATION\n{outcome}\n" + "-"*40)

                    observation = Observation(action=action, outcome=outcome)
                    if action.parameters is not None:
                        action.parameters.pop("vr", None)
                        action.parameters.pop("subtitles", None)
                        action.parameters.pop("_log_meta", None)
                        action.parameters.pop("_answer_log", None)
                        action.parameters.pop("_frame_scan", None)

                    # Entity-anchored catalog tracking (before building step extra)
                    catalog_before = copy.deepcopy(self.anchored_objects) if self.entity_anchored else None
                    catalog_after = None
                    catalog_added_ids = None
                    cat_log_meta = {}

                    if action.function_name != "answer" and self.entity_anchored:
                        if action.function_name == "overview" and not self.anchored_objects:
                            from .tools.scenegraph_tools import extract_anchored_catalog
                            self.anchored_objects = extract_anchored_catalog(
                                outcome,
                                self.config.get("scenegraph_object_categories", {}),
                                self.config,
                                log_meta=cat_log_meta,
                            )
                            if self.verbose and self.anchored_objects:
                                obj_names = [f"ID {o['object_id']}: {o['category']}" for o in self.anchored_objects]
                                print(f"[Entity-Anchored] Catalog anchored with {len(self.anchored_objects)} entities:\n  " + ", ".join(obj_names))
                        elif action.function_name in ("skim", "focus") and self.anchored_objects:
                            from .tools.scenegraph_tools import update_anchored_catalog_from_observation
                            updated_catalog = update_anchored_catalog_from_observation(
                                self.anchored_objects,
                                outcome,
                                self.config.get("scenegraph_object_categories", {}),
                                self.config,
                                log_meta=cat_log_meta,
                            )
                            if len(updated_catalog) > len(self.anchored_objects):
                                new_items = updated_catalog[len(self.anchored_objects):]
                                self.anchored_objects = updated_catalog
                                if self.verbose:
                                    new_names = [f"ID {o['object_id']}: {o['category']}" for o in new_items]
                                    print(f"[Entity-Anchored] Appended {len(new_items)} new entity/props:\n  " + ", ".join(new_names))
                        if cat_log_meta.get("catalog_update_error"):
                            self.log_errors.append({
                                "video": self.video_id,
                                "step": step + 1,
                                "message": cat_log_meta["catalog_update_error"],
                            })
                        catalog_after = copy.deepcopy(self.anchored_objects)
                        before_ids = {o.get("object_id") for o in (catalog_before or []) if isinstance(o, dict)}
                        catalog_added_ids = [
                            o.get("object_id")
                            for o in (catalog_after or [])
                            if isinstance(o, dict) and o.get("object_id") not in before_ids
                        ]
                    elif self.entity_anchored:
                        catalog_after = copy.deepcopy(self.anchored_objects)
                        catalog_added_ids = []

                    # Optional logging-only triplet extraction (never added to self.messages)
                    reply_triplets = None
                    if action.function_name in ("overview", "skim", "focus") and self.config.get("log_reply_triplets", True):
                        try:
                            from .tools.scenegraph_tools import extract_reply_triplets
                            reply_triplets = extract_reply_triplets(outcome, self.config)
                        except Exception as log_exc:
                            self.log_errors.append({
                                "video": self.video_id,
                                "step": step + 1,
                                "message": f"extract_reply_triplets failed: {log_exc}",
                            })
                        if self.ledger is not None and reply_triplets:
                            self.ledger.add_reply(
                                reply_triplets,
                                action.function_name,
                                step + 1,
                                window=tool_log_meta.get("used_window"),
                                frame_times=tool_log_meta.get("frame_times"),
                            )
                    if action.function_name == "focus":
                        self.harness_log["focus_checks"] += 1
                    if action.function_name in ("overview", "skim", "focus"):
                        self.harness_log["frames_sent"] += int(tool_log_meta.get("num_frames") or 0)
                    if action.function_name == "answer" and isinstance(ans_log, dict):
                        self.harness_log["answer_guard"] = ans_log.get("harness")

                    step_model_calls = drain_recorded_calls()
                    step_extra = {
                        "forced": bool(step_forced),
                        "requested_window": tool_log_meta.get("requested_window"),
                        "used_window": tool_log_meta.get("used_window"),
                        "window_was_clipped": tool_log_meta.get("window_was_clipped"),
                        "frame_times": tool_log_meta.get("frame_times"),
                        "frame_indices": tool_log_meta.get("frame_indices"),
                        "num_frames": tool_log_meta.get("num_frames"),
                        "vlm_query": tool_log_meta.get("vlm_query"),
                        "vlm_prompt_full": tool_log_meta.get("vlm_prompt_full"),
                        "vlm_reply_full": tool_log_meta.get("vlm_reply_full"),
                        "reply_triplets": reply_triplets,
                        "catalog_before": catalog_before,
                        "catalog_after": catalog_after,
                        "catalog_added_ids": catalog_added_ids,
                        "catalog_update_input_chars": cat_log_meta.get("catalog_update_input_chars") if self.entity_anchored else None,
                        "catalog_update_reply_full": cat_log_meta.get("catalog_update_reply_full") if self.entity_anchored else None,
                        "model_calls": step_model_calls,
                    }

                    self.trajectory_steps.append(
                        TrajectoryStep(
                            step_id=step + 1,
                            thought=thought,
                            action=action,
                            observation=observation,
                            extra=step_extra,
                        )
                    )

                    if action.function_name == "answer":
                        self.final_answer = outcome
                        break

                    from .tools.scenegraph_tools import _deduplicate_observation_text
                    stored_outcome = (
                        _deduplicate_observation_text(outcome)
                        if "qwen" in str(self.model_name).lower()
                        else outcome
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": action.function_id,
                            "content": f"Observation from `{str(action.to_dict())}`:\n{stored_outcome}",
                        }
                    )

                if self.final_answer is not None:
                    break
        finally:
            stop_call_recording()

        return Trajectory(
            question=self.question,
            steps=self.trajectory_steps,
            final_answer=self.final_answer or "",
            finish_reason="answer_tool" if self.final_answer else "max_steps",
        )