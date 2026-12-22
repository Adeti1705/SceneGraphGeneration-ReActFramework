"""
CLI backend: serves the gateway from the official headless Antigravity CLI (`agy`) instead of the IDE's language
server, so the Antigravity IDE (~2.1 GB RAM) no longer has to run.  One `agy` process is ~220-300 MB.

How a request runs
------------------
* Every request runs in its own `agy --input-format stream-json --output-format stream-json` process (one
  conversation per process; a turn cannot be cancelled except by killing its process).
* A small pool keeps `pool_size` pre-warmed spare processes (cold start is 6-8 s of network auth; a warm spare
  answers "Hi" in ~1.5 s).  At most `max_procs` CLI processes (spares + running turns + short helper commands such
  as `agy models`) are alive at once; a request that finds no free slot evicts an idle spare, or waits.
* A spare is claimed, the request is written as ONE stream-json line, `step_update.text_delta` chunks are streamed
  as deltas, and after the `result` event stdin is closed (the process exits).  A new spare is spawned at once.
* Multi-turn: /api/chat sends the history as a transcript.  Kept conversations (keep_conversation /
  conversation_id) keep their transcript here in the gateway AND, by default, their agy process: after a turn the
  process is not closed but "held" for the conversation (agy's stream-json mode runs one turn per stdin line in the
  same agy conversation), so the next turn sends only the new message to a warm process that already has the
  history.  A held process is released (the conversation then falls back to replaying its transcript on a fresh
  process) when it idles longer than GEMINI_GATEWAY_AGY_HOLD_S, when its slot is needed (a request with no free
  slot, or a spare pool with no spare left), when the conversation switches model / effort / system text, or when
  the turn on it fails (tool step, crash, cancel).  GEMINI_GATEWAY_AGY_HOLD=0 turns holding off.

Tool-free agent (only documented CLI features; nothing global is touched)
-------------------------------------------------------------------------
The CLI runs in a dedicated workspace (`<state_dir>/ws`, its own `git init`) that holds a project custom agent
`.agents/agents/jfgw/agent.md` with `excludeDefaultComponents: true`, `inheritCustomizations: false`,
`inheritMcp: false`, `tools: []` and `hooks: [<ws>/.agents/hooks.json]` (a deny-all PreToolUse hook), and every
process gets `--agent jfgw --disable-slash-commands --sandbox --log-file <state_dir>/logs/...`.

If agent.md ever failed to parse, agy would silently fall back to its default agent (all tools).  Guards:
1. startup: `agy -p /agents` (no turn, no conversation) must list the agent, else the backend is not ready;
2. before a message is sent: the process's own --log-file must not contain `Agent "jfgw" not found`;
3. during a turn: any step other than user_input / agent_response (a tool or subagent step) kills the process at
   once (SIGKILL); nothing is ever approved.  If no text was streamed yet, the request is retried once on a fresh
   process with a reminder (the model occasionally reaches for `manage_task`, the one built-in tool agy keeps even
   with `tools: []`); otherwise it fails with BridgeToolBlockedError (HTTP 422, tool_step_blocked);
4. after a turn: input tokens far above the size of the message (the default agent adds ~12k) fail the request;
5. the workspace hooks.json itself denies every tool call even for the default agent.

What accumulates: every agy process (also a spare that never ran a turn) creates a conversation in
~/.gemini/antigravity-cli/{conversations,brain,presence,annotations}; brain/<id>/.system_generated/logs/
transcript_full.jsonl holds the full prompt and reply in plain text.  The CLI has no non-interactive delete, so the
gateway leaves them (ids are appended to $GEMINI_GATEWAY_CASCADE_LOG when set).  The CLI's own log goes to <state_dir>/logs and is
deleted after a clean run.
"""

import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    from .bridge import (BridgeConnectionError, BridgeConversationBusyError, BridgeError, BridgeModelError,
                         BridgeRequestError, BridgeTimeoutError, BridgeToolBlockedError)
except ImportError:
    class BridgeError(Exception):
        pass

    class BridgeConnectionError(BridgeError):
        pass

    class BridgeModelError(BridgeError):
        pass

    class BridgeTimeoutError(BridgeError):
        pass

    class BridgeToolBlockedError(BridgeError):
        pass

    class BridgeRequestError(BridgeError):
        pass

    class BridgeConversationBusyError(BridgeRequestError):
        pass

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


class AgyProcessDiedError(BridgeConnectionError):
    """The turn's agy process died without a result and without a non-retryable AGY_ERROR (transient: HTTP 503)."""

AGENT_NAME = "jfgw"
EFFORTS = ("low", "medium", "high", "max")
_EFFORT_RANK = {"low": 0, "medium": 1, "high": 2, "max": 3}
TIERS = ("low", "medium", "high")
SAFE_STEP_TYPES = frozenset({"user_input", "agent_response"})
DEFAULT_SYSTEM = "You are a helpful assistant."
DEFAULT_MODEL = os.environ.get("GEMINI_GATEWAY_DEFAULT_MODEL", "gemini-3.8-flash-high")   # 2026-12-10: 3.8 flash gone from agy; override

# Fallback catalog (agy 1.2.x `agy models`, 2026-09-30) used only if `agy models` cannot be read.
KNOWN_AGY_MODELS = {
    "gemini-3.8-flash-high": "Gemini 3.8 Flash (High)", "gemini-3.8-flash-medium": "Gemini 3.8 Flash (Medium)",
    "gemini-3.8-flash-low": "Gemini 3.8 Flash (Low)", "gemini-3.7-flash-high": "Gemini 3.7 Flash (High)",
    "gemini-3.7-flash-medium": "Gemini 3.7 Flash (Medium)", "gemini-3.7-flash-low": "Gemini 3.7 Flash (Low)",
    "gemini-3.6-flash-high": "Gemini 3.6 Flash (High)", "gemini-3.6-flash-medium": "Gemini 3.6 Flash (Medium)",
    "gemini-3.6-flash-low": "Gemini 3.6 Flash (Low)", "gemini-3.1-pro-high": "Gemini 3.1 Pro (High)",
    "gemini-3.1-pro-low": "Gemini 3.1 Pro (Low)", "claude-sonnet-4-6": "Claude Sonnet 4.6 (Thinking)",
    "claude-opus-4-6-thinking": "Claude Opus 4.6 (Thinking)", "gpt-oss-120b-medium": "GPT-OSS 120B (Medium)",
}

# Kept short on purpose: it is sent with every request (the old 1.7 KB body cost ~300 input tokens per call).
# Empty on purpose: the gateway adds no instructions of its own to any request (the agent file only carries the
# tool-free frontmatter).  A stray manage_task call is caught by the tool guard and retried with RETRY_NOTE.
AGENT_BODY = "\n"

DENY_ALL_SH = """#!/bin/sh
# Gateway deny-all PreToolUse hook: every tool call is denied; one audit line (tool name only) per call.
payload=$(cat)
name=$(printf '%s' "$payload" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("toolCall",{}).get("name","?"))' 2>/dev/null)
echo "$(date +%s) DENIED $name" >> "$(dirname "$0")/deny.log"
printf '{"decision":"deny","reason":"Tools are disabled for this gateway agent."}\\n'
"""

HOOKS_JSON = {"gateway-deny-all-tools": {"PreToolUse": [
    {"matcher": "*", "hooks": [{"type": "command", "command": "./hooks_bin/deny_all.sh", "timeout": 5}]}]}}


def agent_md(hooks_path: str) -> str:
    """agent.md for the tool-free gateway agent.  `hooks:` MUST be a list of paths (an inline map breaks parsing and
    agy then silently falls back to the default agent)."""
    return ("---\n"
            f"name: {AGENT_NAME}\n"
            "description: Tool-free chat agent for the local API gateway (system text arrives in each message).\n"
            "mainAgent: true\n"
            "subagent: false\n"
            "excludeDefaultComponents: true\n"
            "inheritCustomizations: false\n"
            "inheritMcp: false\n"
            "tools: []\n"
            "hooks:\n"
            f"  - {json.dumps(hooks_path)}\n"
            "---\n" + AGENT_BODY)


_TAG_RE = re.compile(r"<(/?)(system_instructions|request)\s*>", re.IGNORECASE)


def _esc(text: str) -> str:
    """Keep caller text from closing / opening our envelope tags."""
    return _TAG_RE.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}&gt;", text or "")


RETRY_NOTE = ("<gateway_note>\nYour previous attempt at this request called a tool. You have no usable tools here "
              "(manage_task included): answer with text only.\n</gateway_note>\n\n")


def build_message(system: Optional[str], history: List[Tuple[str, str]], prompt: str, retry_note: bool = False) -> str:
    """The single user message: system text + request (history as a transcript).  Nothing is added that the caller
    did not send: no default system prompt, and a plain prompt with no system text and no history goes as is."""
    if history:
        lines = []
        for u, a in history:
            lines += [f"User: {u}", f"Assistant: {a}"]
        lines.append(f"User: {prompt}")
        body = "\n".join(lines)
    else:
        body = prompt
    note = RETRY_NOTE if retry_note else ""
    if not (system or "").strip():
        if not history:
            return note + _esc(body)
        return note + "<request>\n" + _esc(body) + "\n</request>"
    return (note + "<system_instructions>\n" + _esc(system) + "\n</system_instructions>\n\n"
            "<request>\n" + _esc(body) + "\n</request>")


def build_continue_message(prompt: str, retry_note: bool = False) -> str:
    """The next user message on a held process: that agy conversation already holds the system text and the
    earlier turns, so only the new request is sent."""
    return (RETRY_NOTE if retry_note else "") + "<request>\n" + _esc(prompt) + "\n</request>"


def split_tier(slug: str) -> Tuple[str, Optional[str]]:
    for t in TIERS:
        if slug.endswith("-" + t):
            return slug[:-len(t) - 1], t
    return slug, None


# ----------------------------------------------------------------------------------------------- /proc helpers
def _rss_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _children(pid: int) -> List[int]:
    out: List[int] = []
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{tid}/children") as f:
                    out += [int(x) for x in f.read().split()]
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    return out


def tree_rss_kb(pid: int) -> int:
    seen, stack, total = set(), [pid], 0
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += _rss_kb(p)
        stack += _children(p)
    return total


def ide_rss_mb() -> Dict[str, Any]:
    """RSS of the Antigravity IDE (its Electron processes and language servers), for comparison in /health."""
    if not os.path.isdir("/proc"):
        return {"rss_mb": 0.0, "processes": 0}
    total, n = 0, 0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read(400)
        except OSError:
            continue
        if b"antigravity-ide" in cmd:
            total += _rss_kb(int(d))
            n += 1
    return {"rss_mb": round(total / 1024, 1), "processes": n}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def default_agy_path() -> str:
    env_path = os.environ.get("GEMINI_GATEWAY_AGY_PATH")
    if env_path:
        return env_path
    found = shutil.which("agy")
    if found:
        return found
    for candidate in ("~/.gemini/bin/agy", "~/.local/bin/agy", "/opt/homebrew/bin/agy", "/usr/local/bin/agy"):
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return os.path.expanduser("~/.local/bin/agy")


# ----------------------------------------------------------------------------------------------- one CLI process
class _Proc:
    """One `agy` stream-json process.  States: starting -> ready -> busy -> [held <-> busy]* -> closing | killed ->
    exited ("held": idle between two turns of the kept conversation `conv_id`, see AgyBackend.iter_generate)."""

    def __init__(self, backend: "AgyBackend", key: str, seq: int, claimed: bool):
        self.backend = backend
        self.key = key                       # resolved model slug (--model)
        self.seq = seq
        self.created = time.time()
        self.init_at: Optional[float] = None
        self.init: Optional[Dict[str, Any]] = None
        self.conversation_id: Optional[str] = None
        self.claimed = claimed
        self.state = "starting"
        self.kill_reason: Optional[str] = None
        self.keep_log = False                # keep the CLI log of failed / killed turns for debugging
        self.returncode: Optional[int] = None
        self.turn_started = False
        self.conv_id: Optional[str] = None       # the kept conversation this process is held for ("held" state)
        self.chars = 0                           # characters exchanged on this process (overhead guard)
        self.turns = 0
        self.ctx_tokens = 0                      # tokens of the held conversation so far (last turn's in + out)
        self.last_used = time.time()
        self.events: "collections.deque" = collections.deque()
        self._ev_cond = threading.Condition()
        self._init_evt = threading.Event()
        self.stderr_tail: "collections.deque[str]" = collections.deque(maxlen=60)
        self.log_path = os.path.join(backend.log_dir, f"agy-{os.getpid()}-{seq}.log")
        argv = [backend.agy_path, "--input-format", "stream-json", "--output-format", "stream-json",
                "--agent", AGENT_NAME, "--disable-slash-commands", "--model", key, "--log-file", self.log_path]
        if backend.sandbox:
            argv.append("--sandbox")
        self.argv = argv
        try:
            self.popen = subprocess.Popen(argv, cwd=backend.workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                          bufsize=1, start_new_session=True, env=backend.child_env())
        except OSError as e:
            raise BridgeConnectionError(f"cannot start the agy CLI ({backend.agy_path}): {e}") from None
        self.pid = self.popen.pid
        threading.Thread(target=self._read_stdout, name=f"agy-out-{self.pid}", daemon=True).start()
        threading.Thread(target=self._read_stderr, name=f"agy-err-{self.pid}", daemon=True).start()

    # ------------------------------------------------------------------ readers
    def _read_stderr(self) -> None:
        try:
            for line in self.popen.stderr:
                line = line.rstrip("\n")
                if line:
                    self.stderr_tail.append(line[:500])
        except (OSError, ValueError):
            pass

    def _read_stdout(self) -> None:
        try:
            for line in self.popen.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    self.stderr_tail.append("stdout: " + line[:300])
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("event") == "init" and self.init is None:
                    self.init = ev.get("init") if isinstance(ev.get("init"), dict) else {}
                    self.conversation_id = ev.get("conversation_id")
                    self.init_at = time.time()
                    if self.state == "starting":
                        self.state = "busy" if self.claimed else "ready"
                    self._init_evt.set()
                    self.backend._on_init(self)
                    continue
                self._push(ev)
        except (OSError, ValueError):
            pass
        try:
            self.returncode = self.popen.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGKILL)
            try:
                self.returncode = self.popen.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self._push({"event": "__eof__"})
        self._init_evt.set()
        self.backend._on_exit(self)

    def _push(self, ev: Dict[str, Any]) -> None:
        with self._ev_cond:
            self.events.append(ev)
            self._ev_cond.notify_all()

    def next_event(self, timeout: float) -> Optional[Dict[str, Any]]:
        with self._ev_cond:
            if not self.events:
                self._ev_cond.wait(max(0.0, timeout))
            return self.events.popleft() if self.events else None

    # ------------------------------------------------------------------ control
    def alive(self) -> bool:
        return self.popen.poll() is None

    def usable(self) -> bool:
        return self.state in ("starting", "ready") and self.alive()

    def wait_init(self, deadline: float) -> bool:
        self._init_evt.wait(max(0.0, deadline - time.time()))
        return self.init is not None and self.alive()

    def fallback_detected(self) -> bool:
        """agy logs `Agent "<name>" not found, falling back to default` when agent.md did not load."""
        try:
            with open(self.log_path, errors="replace") as f:
                data = f.read()
        except OSError:
            return False
        return f'Agent "{AGENT_NAME}" not found' in data or \
            bool(re.search(r"Agent \"[^\"]*\" not found, falling back to default", data))

    def drain(self) -> None:
        with self._ev_cond:
            self.events.clear()

    def send(self, text: str) -> None:
        self.turn_started = True
        line = json.dumps({"event": "user", "message": {"content": text}}, ensure_ascii=False)
        try:
            self.popen.stdin.write(line + "\n")
            self.popen.stdin.flush()
        except (OSError, ValueError) as e:
            raise AgyProcessDiedError(f"agy process {self.pid} did not accept the message: {e}") from None

    def _signal(self, sig: int) -> None:
        if self.popen.poll() is not None:
            return
        try:
            os.killpg(self.pid, sig)          # own session (start_new_session): pgid == pid; hooks die too
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(self.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def finish(self) -> None:
        """Turn done (or idle spare retired): close stdin, agy exits by itself; SIGKILL if it lingers."""
        if self.state not in ("killed", "exited"):
            self.state = "closing"
        try:
            self.popen.stdin.close()
        except (OSError, ValueError):
            pass
        self._later_kill(10.0)

    def kill(self, reason: str, hard: bool = False, keep_log: bool = True) -> None:
        """Stop now: SIGKILL (tool guard) or SIGTERM with a 1.5 s grace (cancel / timeout)."""
        if self.state != "exited":
            self.state = "killed"
        self.kill_reason = self.kill_reason or reason
        self.keep_log = self.keep_log or keep_log
        self._signal(signal.SIGKILL if hard else signal.SIGTERM)
        try:
            self.popen.stdin.close()
        except (OSError, ValueError):
            pass
        if not hard:
            self._later_kill(1.5)

    def _later_kill(self, delay: float) -> None:
        def run():
            try:
                self.popen.wait(timeout=delay)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
        threading.Thread(target=run, daemon=True).start()

    def agy_error(self) -> Optional[Dict[str, Any]]:
        for line in reversed(self.stderr_tail):
            if line.startswith("AGY_ERROR:"):
                try:
                    return json.loads(line[len("AGY_ERROR:"):].strip())
                except ValueError:
                    return {"short_error": line[len("AGY_ERROR:"):].strip()}
        return None

    def error_text(self) -> str:
        info = self.agy_error()
        if info:
            return str(info.get("short_error") or info.get("status") or info)
        errs = [ln for ln in self.stderr_tail if ln.lower().startswith("error")]
        if errs:
            return errs[-1][:300]
        return (self.stderr_tail[-1] if self.stderr_tail else f"exit code {self.returncode}")[:300]

    def describe(self) -> Dict[str, Any]:
        now = time.time()
        return {"pid": self.pid, "model": self.key, "state": self.state, "claimed": self.claimed,
                "age_s": round(now - self.created, 1), "conversation": self.conv_id, "turns": self.turns,
                "init_s": round(self.init_at - self.created, 2) if self.init_at else None,
                "rss_mb": round(tree_rss_kb(self.pid) / 1024, 1) if self.alive() else 0.0}


# ----------------------------------------------------------------------------------------------- ACP transport
class _AcpSession:
    """One ACP session (= one agy conversation) on the shared `agy acp` host.  Duck-types the parts of _Proc that
    the kept-conversation code uses (state / key / conv_id / alive / finish / kill / describe).  States: busy ->
    [held <-> busy]* -> closed."""

    def __init__(self, host: "_AcpHost", sid: str, key: str):
        self.host = host
        self.sid = sid
        self.conversation_id = sid
        self.key = key
        self.pid = host.pid
        self.created = time.time()
        self.state = "busy"
        self.claimed = True
        self.kill_reason: Optional[str] = None
        self.conv_id: Optional[str] = None
        self.chars = 0
        self.turns = 0
        self.ctx_tokens = 0
        self.last_used = time.time()
        self.events: "collections.deque" = collections.deque()
        self._ev_cond = threading.Condition()

    def push(self, ev: Dict[str, Any]) -> None:
        with self._ev_cond:
            self.events.append(ev)
            self._ev_cond.notify_all()

    def next_event(self, timeout: float) -> Optional[Dict[str, Any]]:
        with self._ev_cond:
            if not self.events:
                self._ev_cond.wait(max(0.0, timeout))
            return self.events.popleft() if self.events else None

    def drain(self) -> None:
        with self._ev_cond:
            self.events.clear()

    def alive(self) -> bool:
        return self.state != "closed" and self.host.alive()

    def prompt(self, text: str, images: Optional[List[Dict[str, Any]]] = None) -> None:
        blocks: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for img in (images or []):
            data = img.get("data") or img.get("inline_data")
            mime = img.get("mimeType") or img.get("mime_type") or "image/jpeg"
            if data:
                blocks.append({"type": "image", "data": data, "mimeType": mime})
        self.host.call("session/prompt", {"sessionId": self.sid, "prompt": blocks},
                       lambda msg: self.push({"__done__": msg}))

    def finish(self) -> None:
        """Turn done / conversation released: close the session (its conversation stays stored by agy)."""
        if self.state == "closed":
            return
        self.state = "closed"
        self.host.forget(self.sid)
        if self.host.alive():
            self.host.call("session/close", {"sessionId": self.sid}, None)

    def kill(self, reason: str, hard: bool = False, keep_log: bool = True) -> None:
        """Stop a running turn at once (session/cancel), then close the session.  `hard` / `keep_log` are accepted
        for _Proc compatibility; the host process is shared and stays up."""
        if self.state == "closed":
            return
        self.kill_reason = self.kill_reason or reason
        if self.host.alive():
            self.host.notify("session/cancel", {"sessionId": self.sid})
        self.finish()

    def describe(self) -> Dict[str, Any]:
        return {"session": self.sid, "model": self.key, "state": self.state, "conversation": self.conv_id,
                "turns": self.turns, "age_s": round(time.time() - self.created, 1)}


class _AcpHost:
    """One long-lived `agy acp` process (JSON-RPC 2.0 over stdio) that serves every request as its own session.
    A new session costs ~20-60 ms (vs 6-8 s for a new stream-json process), each session picks its own model /
    effort variant with session/set_model, and sessions run concurrently in the one process."""

    def __init__(self, backend: "AgyBackend", seq: int):
        self.backend = backend
        self.seq = seq
        self.created = time.time()
        self.ready_at: Optional[float] = None
        self.log_path = os.path.join(backend.log_dir, f"agy-acp-{os.getpid()}-{seq}.log")
        argv = [backend.agy_path, "acp", "--agent", AGENT_NAME, "--disable-telemetry", "--log-file", self.log_path]
        if backend.sandbox:
            argv.append("--sandbox")
        self.argv = argv
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self._next_id = 0
        self._pending: Dict[int, Any] = {}             # id -> callback(msg) | None
        self.sessions: Dict[str, _AcpSession] = {}
        self.stderr_tail: "collections.deque[str]" = collections.deque(maxlen=60)
        self.returncode: Optional[int] = None
        self.tool_requests = 0
        self.fallback_checked = False
        try:
            self.popen = subprocess.Popen(argv, cwd=backend.workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                          bufsize=1, start_new_session=True, env=backend.child_env())
        except OSError as e:
            raise BridgeConnectionError(f"cannot start `agy acp` ({backend.agy_path}): {e}") from None
        self.pid = self.popen.pid
        threading.Thread(target=self._read_stdout, name=f"acp-out-{self.pid}", daemon=True).start()
        threading.Thread(target=self._read_stderr, name=f"acp-err-{self.pid}", daemon=True).start()

    # ------------------------------------------------------------------ wire
    def alive(self) -> bool:
        return self.popen.poll() is None

    def _write(self, obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with self._wlock:
            try:
                self.popen.stdin.write(line)
                self.popen.stdin.flush()
            except (OSError, ValueError) as e:
                raise AgyProcessDiedError(f"agy acp process {self.pid} is gone: {e}") from None

    def call(self, method: str, params: Dict[str, Any], callback) -> int:
        with self._lock:
            self._next_id += 1
            i = self._next_id
            self._pending[i] = callback
        self._write({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        return i

    def notify(self, method: str, params: Dict[str, Any]) -> None:
        try:
            self._write({"jsonrpc": "2.0", "method": method, "params": params})
        except AgyProcessDiedError:
            pass

    def request(self, method: str, params: Dict[str, Any], deadline: float) -> Dict[str, Any]:
        box: Dict[str, Any] = {}
        evt = threading.Event()

        def cb(msg):
            box["msg"] = msg
            evt.set()
        self.call(method, params, cb)
        if not evt.wait(max(0.0, deadline - time.time())):
            raise BridgeTimeoutError(f"agy acp did not answer {method} in time")
        msg = box["msg"]
        if msg.get("__eof__"):
            raise AgyProcessDiedError(f"agy acp exited during {method}: {self.error_text()}")
        if "error" in msg:
            err = msg["error"] or {}
            raise BridgeModelError(f"agy acp {method} failed: {err.get('message') or err}")
        return msg.get("result") or {}

    def _read_stderr(self) -> None:
        try:
            for line in self.popen.stderr:
                line = line.rstrip("\n")
                if line:
                    self.stderr_tail.append(line[:500])
        except (OSError, ValueError):
            pass

    def _read_stdout(self) -> None:
        try:
            for line in self.popen.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    m = json.loads(line)
                except ValueError:
                    self.stderr_tail.append("stdout: " + line[:300])
                    continue
                if not isinstance(m, dict):
                    continue
                meth = m.get("method")
                if meth is None and "id" in m:                     # a response to one of our calls
                    with self._lock:
                        cb = self._pending.pop(m["id"], None)
                    if cb is not None:
                        cb(m)
                elif meth == "session/update":
                    p = m.get("params") or {}
                    s = self.sessions.get(p.get("sessionId"))
                    if s is not None:
                        s.push({"update": p.get("update") or {}})
                elif meth is not None and "id" in m:               # the agent asks us something: refuse it all
                    p = m.get("params") or {}
                    s = self.sessions.get(p.get("sessionId"))
                    self.tool_requests += 1
                    if meth == "session/request_permission":
                        self.notify_result(m["id"], {"outcome": {"outcome": "cancelled"}})
                    else:
                        self._send_error(m["id"], f"{meth} is not available: this gateway agent has no tools")
                    if s is not None:
                        tc = p.get("toolCall") or {}
                        s.push({"__agent_request__": meth, "tool": tc.get("title") or tc.get("kind") or meth})
        except (OSError, ValueError):
            pass
        try:
            self.returncode = self.popen.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGKILL)
            try:
                self.returncode = self.popen.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        with self._lock:
            pending, self._pending = list(self._pending.values()), {}
        for cb in pending:
            if cb is not None:
                cb({"__eof__": True})
        for s in list(self.sessions.values()):
            s.push({"__eof__": True})
        self.backend._on_host_exit(self)

    def notify_result(self, i: Any, result: Dict[str, Any]) -> None:
        try:
            self._write({"jsonrpc": "2.0", "id": i, "result": result})
        except AgyProcessDiedError:
            pass

    def _send_error(self, i: Any, message: str) -> None:
        try:
            self._write({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": message}})
        except AgyProcessDiedError:
            pass

    # ------------------------------------------------------------------ control
    def _signal(self, sig: int) -> None:
        if self.popen.poll() is not None:
            return
        try:
            os.killpg(self.pid, sig)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(self.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def stop(self, hard: bool = False) -> None:
        if hard:
            self._signal(signal.SIGKILL)
            return
        try:
            self.popen.stdin.close()
        except (OSError, ValueError):
            pass
        self._signal(signal.SIGTERM)

    def forget(self, sid: str) -> None:
        self.sessions.pop(sid, None)

    def error_text(self) -> str:
        tail = [l for l in self.stderr_tail if l.strip()]
        rc = self.popen.poll()
        return (tail[-1] if tail else "") + (f" (exit {rc})" if rc is not None else "")

    def fallback_detected(self) -> bool:
        try:
            with open(self.log_path, errors="replace") as f:
                data = f.read()
        except OSError:
            return False
        return f'Agent "{AGENT_NAME}" not found' in data or \
            bool(re.search(r"Agent \"[^\"]*\" not found, falling back to default", data))

    def new_session(self, key: str, deadline: float) -> _AcpSession:
        res = self.request("session/new", {"cwd": self.backend.workspace, "mcpServers": []}, deadline)
        sid = res.get("sessionId")
        if not sid:
            raise BridgeModelError("agy acp session/new returned no sessionId")
        s = _AcpSession(self, sid, key)
        self.sessions[sid] = s
        try:
            if (res.get("models") or {}).get("currentModelId") != key:
                self.request("session/set_model", {"sessionId": sid, "modelId": key}, deadline)
        except BaseException:
            s.finish()
            raise
        return s

    def describe(self) -> Dict[str, Any]:
        sess = list(self.sessions.values())
        return {"pid": self.pid, "model": "*", "state": "ready" if self.ready_at else "starting", "claimed": False,
                "age_s": round(time.time() - self.created, 1), "conversation": None, "turns": None,
                "init_s": round(self.ready_at - self.created, 2) if self.ready_at else None,
                "rss_mb": round(tree_rss_kb(self.pid) / 1024, 1), "transport": "acp",
                "sessions_busy": sum(1 for s in sess if s.state == "busy"),
                "sessions_held": sum(1 for s in sess if s.state == "held")}


# ----------------------------------------------------------------------------------------------- backend
class AgyBackend:
    """Drop-in replacement for LanguageServerBridge (same generate / iter_generate / conversation API)."""

    kind = "agy"

    def __init__(self, agy_path: Optional[str] = None, state_dir: Optional[str] = None,
                 pool_size: Optional[int] = None, max_procs: Optional[int] = None,
                 effort: Optional[str] = None, default_model: Optional[str] = None, sandbox: Optional[bool] = None,
                 transport: Optional[str] = None):
        self.agy_path = agy_path or default_agy_path()
        # "acp" (default): one long-lived `agy acp` process, one session per request (no cold start per request or
        # per effort switch).  "stream": the older one-stream-json-process-per-request mode with a spare pool.
        self.transport = (transport or os.environ.get("GEMINI_GATEWAY_AGY_TRANSPORT") or "acp").strip().lower()
        if self.transport not in ("acp", "stream"):
            raise ValueError(f"transport must be acp or stream, not {self.transport!r}")
        self._host: Optional[_AcpHost] = None
        self._host_seq = 0
        self._host_lock = threading.Lock()
        self._host_ready = threading.Event()
        self._host_failures = 0
        self._acp_max_sessions = max(1, _env_int("GEMINI_GATEWAY_AGY_ACP_MAX_SESSIONS", 16))
        self._acp_sem = threading.BoundedSemaphore(self._acp_max_sessions)
        self.state_dir = os.path.abspath(state_dir or os.environ.get("GEMINI_GATEWAY_AGY_STATE_DIR")
                                         or os.path.join(PKG_DIR, "agy_state"))
        self.workspace = os.path.join(self.state_dir, "ws")
        self.log_dir = os.path.join(self.state_dir, "logs")
        self.pool_size = max(0, pool_size if pool_size is not None else _env_int("GEMINI_GATEWAY_AGY_POOL", 1))
        self.max_procs = max(1, max_procs if max_procs is not None else _env_int("GEMINI_GATEWAY_AGY_MAX_PROCS", 2))
        self.pool_size = min(self.pool_size, self.max_procs)
        # Default "model": the tier named in the requested model is honoured (gemini-3.8-flash-high runs as High),
        # so a client that picks a -high model gets it.  --effort low|medium|high|max overrides every request
        # that has no "effort" field of its own (faster / cheaper, but then the model name no longer decides).
        eff = (effort or os.environ.get("GEMINI_GATEWAY_EFFORT") or "model").strip().lower()
        if eff not in EFFORTS + ("model",):
            raise ValueError(f"effort must be one of {EFFORTS + ('model',)}, not {eff!r}")
        self.default_effort = eff
        self.default_model = default_model or os.environ.get("GEMINI_GATEWAY_AGY_DEFAULT_MODEL") or DEFAULT_MODEL
        self.sandbox = sandbox if sandbox is not None else os.environ.get("GEMINI_GATEWAY_AGY_SANDBOX", "1") != "0"
        self.spare_max_age = _env_float("GEMINI_GATEWAY_AGY_SPARE_MAX_AGE_S", 6 * 3600.0)
        self.max_overhead_tokens = _env_int("GEMINI_GATEWAY_AGY_MAX_OVERHEAD_TOKENS", 6000)
        self.janitor_interval = _env_float("GEMINI_GATEWAY_AGY_JANITOR_S", 5.0)
        self.retry_interval = _env_float("GEMINI_GATEWAY_AGY_RETRY_S", 60.0)
        self.crash_retries = max(0, _env_int("GEMINI_GATEWAY_AGY_CRASH_RETRIES", 1))
        self.tool_retries = max(0, _env_int("GEMINI_GATEWAY_AGY_TOOL_RETRIES", 1))
        self.hold = os.environ.get("GEMINI_GATEWAY_AGY_HOLD", "1").strip().lower() not in ("0", "false", "no", "off")
        self.hold_idle_s = _env_float("GEMINI_GATEWAY_AGY_HOLD_S", 900.0)
        self.tool_after_text = os.environ.get("GEMINI_GATEWAY_AGY_TOOL_AFTER_TEXT", "finish").strip().lower()
        if self.tool_after_text not in ("finish", "error"):
            raise ValueError("GEMINI_GATEWAY_AGY_TOOL_AFTER_TEXT must be finish or error")

        self.version: Optional[str] = None
        self.verified = False
        self.ready = False
        self.last_error: Optional[str] = None
        self.started_at: Optional[float] = None
        self._catalog: Dict[str, str] = {}
        self._catalog_ts = 0.0
        self._quota: Tuple[float, Dict[str, Any]] = (0.0, {})

        self._cond = threading.Condition(threading.RLock())
        self._procs: List[_Proc] = []
        self._helpers = 0
        self._seq = 0
        # the model variants (model + effort slugs) of the latest requests, most recent first: the spares follow
        # them, one spare per variant when the pool has room (a chat that alternates effort stays warm)
        self._spare_keys: List[str] = []
        self._spawn_failures = 0
        self._next_spawn_at = 0.0
        self._stop = threading.Event()
        self._janitor: Optional[threading.Thread] = None
        self._last_verify_try = 0.0

        self._lock = threading.Lock()
        # kept conversations: id -> {system, turns: [(user, assistant)], model, effort, last_used, busy, ide_agent}
        self.conversations: Dict[str, Dict[str, Any]] = {}
        self.stats = collections.Counter(requests=0, completed=0, spawned=0, warm_hits=0, cold_starts=0,
                                         tool_steps_blocked=0, cancelled=0, timeouts=0, errors=0,
                                         fallback_refusals=0, cli_conversations_created=0, spares_retired=0,
                                         tool_retries=0, tool_calls_suppressed=0, crash_retries=0,
                                         session_warm_turns=0, session_replays=0, holds_released=0)
        # compatibility with the IDE bridge attributes used by app.py
        self.port = None
        self.pid = None

    # ------------------------------------------------------------------ setup
    def child_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env.setdefault("NO_COLOR", "1")
        return env

    def prepare_workspace(self) -> None:
        """Write (idempotently) the dedicated workspace: agent.md, deny-all hooks.json + script, own git repo."""
        agents_dir = os.path.join(self.workspace, ".agents")
        agent_dir = os.path.join(agents_dir, "agents", AGENT_NAME)
        hooks_bin = os.path.join(agents_dir, "hooks_bin")
        for d in (agent_dir, hooks_bin, self.log_dir):
            os.makedirs(d, exist_ok=True)
        hooks_path = os.path.join(agents_dir, "hooks.json")
        files = {os.path.join(agent_dir, "agent.md"): agent_md(hooks_path),
                 hooks_path: json.dumps(HOOKS_JSON, indent=2) + "\n",
                 os.path.join(hooks_bin, "deny_all.sh"): DENY_ALL_SH}
        for path, content in files.items():
            try:
                with open(path) as f:
                    if f.read() == content:
                        continue
            except OSError:
                pass
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.write(content)
            os.replace(tmp, path)
        os.chmod(os.path.join(hooks_bin, "deny_all.sh"), 0o755)
        if not os.path.isdir(os.path.join(self.workspace, ".git")) and shutil.which("git"):
            subprocess.run(["git", "init", "-q", self.workspace], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=15)

    def denied_tool_calls(self) -> int:
        try:
            with open(os.path.join(self.workspace, ".agents", "hooks_bin", "deny.log")) as f:
                return sum(1 for _ in f)
        except OSError:
            return 0

    def _run_cli(self, args: List[str], timeout: float = 60.0) -> subprocess.CompletedProcess:
        """A short helper command (models, /agents, /usage) inside the workspace; counts against max_procs."""
        deadline = time.time() + timeout
        self._reserve_helper_slot(deadline)
        log = os.path.join(self.log_dir, f"helper-{os.getpid()}-{uuid.uuid4().hex[:8]}.log")
        try:
            return subprocess.run([self.agy_path, "--log-file", log] + args, cwd=self.workspace, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace",
                                  timeout=max(1.0, deadline - time.time()), env=self.child_env(),
                                  stdin=subprocess.DEVNULL)
        finally:
            try:
                os.remove(log)                     # the CLI log would otherwise go to ~/.gemini/antigravity-cli/log
            except OSError:
                pass
            with self._cond:
                self._helpers -= 1
                self._cond.notify_all()
            self._replenish()

    def verify_agent(self) -> bool:
        """`agy -p /agents` (read-only slash command: no turn, no conversation) must list our agent."""
        try:
            r = self._run_cli(["-p", "/agents", "--output-format", "json"], timeout=60)
        except (OSError, subprocess.TimeoutExpired, BridgeError) as e:
            self.last_error = f"agent check failed: {e}"
            return False
        names: List[str] = []
        try:
            data = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
            names = list(((data.get("command") or {}).get("data") or {}).get("agents") or []) or \
                [x.strip() for x in str(data.get("response", "")).splitlines() if x.strip()]
        except (ValueError, IndexError, AttributeError):
            names = [x.strip() for x in r.stdout.splitlines() if x.strip()]
        if AGENT_NAME not in names:
            err = (r.stderr or "").strip().splitlines()[-1:] or [""]
            self.last_error = (f"agy did not list the gateway agent {AGENT_NAME!r} (listed: {names or 'none'}; "
                               f"exit {r.returncode}; {err[0][:200]}) - refusing to run: it would fall back to the "
                               "default agent with all tools")
            return False
        return True

    def load_models(self) -> Dict[str, str]:
        try:
            r = self._run_cli(["models"], timeout=60)
            cat = {}
            for line in r.stdout.splitlines():
                if "\t" in line:
                    slug, label = line.split("\t", 1)
                    if slug.strip() and " " not in slug.strip():
                        cat[slug.strip()] = label.strip()
            if cat:
                self._catalog, self._catalog_ts = cat, time.time()
        except (OSError, subprocess.TimeoutExpired, BridgeError):
            pass
        return self.catalog()

    def catalog(self) -> Dict[str, str]:
        return dict(self._catalog or KNOWN_AGY_MODELS)

    def _setup(self) -> bool:
        """Workspace, `agy --version`, model catalog and agent check.  Sets ready / verified / last_error."""
        self._last_verify_try = time.time()
        try:
            self.prepare_workspace()
        except OSError as e:
            self.last_error = f"cannot prepare the agy workspace {self.workspace}: {e}"
            return False
        try:
            r = subprocess.run([self.agy_path, "--version"], capture_output=True, text=True, timeout=20,
                               stdin=subprocess.DEVNULL)
            self.version = (r.stdout.strip() or r.stderr.strip()).splitlines()[0][:40] if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired, IndexError) as e:
            self.version = None
            self.last_error = f"agy CLI not usable at {self.agy_path}: {e}"
            return False
        if not self.version:
            self.last_error = f"agy CLI at {self.agy_path} did not report a version"
            return False
        models_t = threading.Thread(target=self.load_models, daemon=True)
        models_t.start()                                    # in parallel with /agents (2 processes)
        self.verified = self.verify_agent()
        models_t.join(60)
        self.ready = self.verified
        if self.ready:
            self.last_error = None
            cat = self.catalog()
            if self.default_model not in cat and cat:
                for preferred in ("gemini-4-neon-medium", "gemini-4-neon-low", "gemini-4-hydrogen-medium"):
                    if preferred in cat:
                        self.default_model = preferred
                        break
                else:
                    self.default_model = sorted(cat)[0]
            if not self._spare_keys:
                self._spare_keys = [self._resolve(self.default_model, None)[0]]
        return self.ready

    def start(self) -> bool:
        """Blocking setup (workspace, version, agent check, model catalog); returns readiness.  The janitor thread
        is ALWAYS started: it pre-warms the pool and, while not ready (CLI missing, mid-update, slow under swap,
        agent check failed), re-runs the whole setup every $GEMINI_GATEWAY_AGY_RETRY_S (60 s)."""
        self.started_at = time.time()
        self._setup()
        if self._janitor is None:
            self._janitor = threading.Thread(target=self._janitor_loop, name="agy-janitor", daemon=True)
            self._janitor.start()
        self._replenish()
        self._prewarm_host()
        return self.ready

    # ------------------------------------------------------------------ ACP host
    def _prewarm_host(self) -> None:
        """Start the `agy acp` host in the background (its first session pays the 6-8 s CLI start-up once)."""
        if self.transport != "acp" or not self.ready or self._stop.is_set():
            return
        if self._host is not None and self._host.alive():
            return

        def run():
            try:
                self._get_host(time.time() + 120)
            except BridgeError as e:
                self.last_error = f"agy acp host: {e}"
        threading.Thread(target=run, name="acp-prewarm", daemon=True).start()

    def _get_host(self, deadline: float) -> Tuple[_AcpHost, bool]:
        """The shared `agy acp` host, (re)started if needed.  (host, was_warm)."""
        h = self._host
        if h is not None and h.alive() and h.ready_at is not None:
            return h, True
        with self._host_lock:
            h = self._host
            if h is not None and h.alive() and h.ready_at is not None:
                return h, True
            if h is not None and h.alive():
                h.stop(hard=True)
            self._host_seq += 1
            h = _AcpHost(self, self._host_seq)
            self._host = h
            self.stats["spawned"] += 1
            try:
                h.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}}, deadline)
                # the first session/new is where agy spends its start-up (auth, model catalog): pay it here once
                s = h.new_session(self._resolve(self.default_model, None)[0], deadline)
                s.finish()
                if h.fallback_detected():
                    self.stats["fallback_refusals"] += 1
                    self.ready = self.verified = False
                    self.last_error = "agy acp did not load the gateway agent (fell back to the default agent); " \
                                      "disabled until the agent check passes again"
                    h.stop(hard=True)
                    raise BridgeError(self.last_error)
                h.fallback_checked = True
            except BridgeError:
                h.stop(hard=True)
                self._host_failures += 1
                raise
            h.ready_at = time.time()
            self._host_failures = 0
            return h, False

    def _on_host_exit(self, h: _AcpHost) -> None:
        with self._host_lock:
            if self._host is h:
                self._host = None
        try:
            if h.returncode == 0 or self._stop.is_set():
                os.remove(h.log_path)
            else:
                self._prune_logs()
        except OSError:
            pass

    def discover_and_connect(self, force_refresh: bool = False) -> bool:
        if not self.ready:
            raise BridgeConnectionError(self.last_error or "agy backend not ready")
        return True

    # ------------------------------------------------------------------ models / effort
    def _resolve(self, model_id: Optional[str], effort: Optional[str]) -> Tuple[str, Optional[str]]:
        """(model slug passed to --model, effort used).  Effort = the request's, else the server default, else
        ("model") the tier in the requested name.  agy rejects --model X-high --effort low, so the effort is applied
        by choosing the family's variant; a family without that variant gets the nearest one (ties: lower)."""
        cat = self.catalog()
        raw = (model_id or self.default_model).strip()
        norm = raw.lower()
        if effort is not None:
            effort = str(effort).strip().lower()
            if effort not in EFFORTS:
                raise BridgeRequestError(f"effort must be one of {', '.join(EFFORTS)}, not {effort!r}")
        family, tier = split_tier(norm)
        variants = {t: f"{family}-{t}" for t in TIERS if f"{family}-{t}" in cat}
        if not variants:
            if norm in cat:
                return norm, None                               # no effort variants (claude-*, gpt-oss-*)
            raise BridgeRequestError(f"unknown model {raw!r} for the agy backend; available: {', '.join(sorted(cat))}")
        want = effort or (self.default_effort if self.default_effort != "model" else None) or tier or "high"
        if want == "max":
            want = "high"
        if want not in variants:
            want = min(variants, key=lambda t: (abs(_EFFORT_RANK[t] - _EFFORT_RANK[want]), _EFFORT_RANK[t]))
        return variants[want], want

    def resolve_model(self, model_id: Optional[str], effort: Optional[str] = None) -> Tuple[str, Optional[str]]:
        return self._resolve(model_id, effort)

    def get_models(self) -> Dict[str, Any]:
        if time.time() - self._catalog_ts > 3600:
            self.load_models()
        cat = self.catalog()
        models = {}
        for slug, label in cat.items():
            try:
                runs_as, eff = self._resolve(slug, None)
            except BridgeError:
                runs_as, eff = slug, None
            models[slug] = {"model": slug, "label": label, "runs_as": runs_as, "effort": eff}
        return {"defaultAgentModelId": self.default_model,
                "models": models,
                "tieredModelIds": {}, "effort_default": self.default_effort,
                "catalog_source": "agy models" if self._catalog else "static fallback"}

    def _usage(self) -> Dict[str, Any]:
        ts, data = self._quota
        if data and time.time() - ts < 60:
            return data
        r = self._run_cli(["-p", "/usage", "--output-format", "json"], timeout=60)
        try:
            obj = json.loads(r.stdout.strip().splitlines()[-1])
            data = ((obj.get("command") or {}).get("data") or {})
        except (ValueError, IndexError, AttributeError):
            data = {}
        if not data.get("groups"):
            raise BridgeError(f"agy -p /usage returned no quota data (exit {r.returncode})")
        self._quota = (time.time(), data)
        return data

    def get_quota_summary(self) -> Dict[str, Any]:
        """`agy -p /usage` (read-only slash command, no turn) in the IDE quota shape used by /api/quota."""
        data = self._usage()
        groups = []
        for g in data.get("groups", []):
            groups.append({"displayName": g.get("name"), "description": g.get("description"), "buckets": [
                {"bucketId": b.get("id"), "displayName": b.get("name"), "window": b.get("window"),
                 "remainingFraction": b.get("remaining_fraction", 0.0), "resetTime": b.get("reset_time"),
                 "description": b.get("description"), "disabled": bool(b.get("disabled", False))}
                for b in g.get("buckets", [])]})
        return {"groups": groups, "description": data.get("description", "")}

    def get_user_status(self) -> Dict[str, Any]:
        return {"userStatus": {"userTier": {"name": "agy CLI account", "id": "agy",
                                            "description": "the agy CLI does not report the account tier"}}}

    # ------------------------------------------------------------------ pool
    def _live_locked(self) -> int:
        return len(self._procs) + self._helpers

    def _spawn_locked(self, key: str, claimed: bool) -> _Proc:
        self._seq += 1
        p = _Proc(self, key, self._seq, claimed)
        self._procs.append(p)
        self.stats["spawned"] += 1
        return p

    def _retire_locked(self, p: _Proc, why: str) -> None:
        if p.state in ("closing", "killed", "exited"):
            return
        p.claimed = True                                    # nobody may claim it any more
        self.stats["spares_retired"] += 1
        if p.init is None:
            p.kill(why, keep_log=False)
        else:
            p.finish()

    def _held_idle_locked(self) -> List[_Proc]:
        """Idle held processes of kept conversations, least recently used first."""
        return sorted((p for p in self._procs if p.state == "held"), key=lambda q: q.last_used)

    def _release_held_locked(self, p: _Proc, why: str) -> None:
        """Let a held process go (its conversation falls back to replaying the transcript on its next turn)."""
        if p.state != "held":
            return
        self.stats["holds_released"] += 1
        p.kill_reason = p.kill_reason or why
        p.finish()

    def _reserve_helper_slot(self, deadline: float) -> None:
        with self._cond:
            while True:
                if self._live_locked() < self.max_procs:
                    self._helpers += 1
                    return
                idle = [p for p in self._procs if not p.claimed and p.state in ("starting", "ready")]
                held = self._held_idle_locked()
                if idle:
                    self._retire_locked(idle[0], "evicted for a helper command")
                elif held:
                    self._release_held_locked(held[0], "evicted for a helper command")
                rem = deadline - time.time()
                if rem <= 0:
                    raise BridgeTimeoutError(f"all {self.max_procs} agy process slots are busy")
                self._cond.wait(min(rem, 0.5))

    def _acquire(self, key: str, deadline: float) -> Tuple[_Proc, bool]:
        """A process for model `key`: a pre-warmed (or warming) spare, else a new one.  (proc, was_warm)."""
        with self._cond:
            while True:
                cands = [p for p in self._procs if not p.claimed and p.key == key and p.usable()]
                if cands:
                    p = sorted(cands, key=lambda q: (q.init is None, q.created))[0]
                    p.claimed = True
                    warm = p.init is not None
                    if p.state == "ready":
                        p.state = "busy"
                    break
                if self._live_locked() < self.max_procs:
                    p, warm = self._spawn_locked(key, claimed=True), False
                    break
                idle = [q for q in self._procs if not q.claimed and q.state in ("starting", "ready")]
                if idle:
                    self._retire_locked(idle[0], "evicted for another model")
                    continue
                held = self._held_idle_locked()
                if held:                                 # an idle kept conversation gives up its process
                    self._release_held_locked(held[0], "slot needed by another request")
                rem = deadline - time.time()
                if rem <= 0:
                    raise BridgeTimeoutError(f"all {self.max_procs} agy processes are busy (GEMINI_GATEWAY_AGY_MAX_PROCS)")
                self._cond.wait(min(rem, 0.5))
            self._note_spare_key(key)
        self.stats["warm_hits" if warm else "cold_starts"] += 1
        self._replenish()
        return p, warm

    @property
    def _spare_key(self) -> Optional[str]:
        """The variant of the latest request (the first spare's model)."""
        return self._spare_keys[0] if self._spare_keys else None

    def _note_spare_key(self, key: str) -> None:
        """Remember a requested variant (most recent first; at most pool_size distinct variants)."""
        self._spare_keys = ([key] + [k for k in self._spare_keys if k != key])[:max(1, self.pool_size)]

    def _spare_quota(self) -> Dict[str, int]:
        """Spares wanted per variant: one for each of the latest pool_size distinct variants, the rest of the pool
        for the most recent one (pool 1: a single spare for the last requested variant)."""
        keys = self._spare_keys[:max(1, self.pool_size)]
        quota = {k: 1 for k in keys}
        if keys:
            quota[keys[0]] += max(0, self.pool_size - len(keys))
        return quota

    def _replenish(self) -> None:
        if self.transport == "acp" or not self.ready or self._stop.is_set() or self.pool_size <= 0 \
                or self._spare_key is None:
            return
        with self._cond:
            if time.time() < self._next_spawn_at:
                return
            quota = self._spare_quota()
            have = {k: 0 for k in quota}
            spares = []
            for p in [q for q in self._procs if not q.claimed and q.usable()]:
                if p.key in have and have[p.key] < quota[p.key]:
                    have[p.key] += 1
                    spares.append(p)
                else:                                    # a spare for a variant nobody asked for lately: replace it
                    self._retire_locked(p, "spare for another model")
            if len(spares) < self.pool_size and self._live_locked() >= self.max_procs:
                # every slot is taken and the pool is short of spares: the least recently used idle kept conversation
                # gives up its process, so a new chat (or the other effort variant) still finds a warm spare (its
                # exit calls _replenish again); at most max_procs - pool_size conversations stay held
                held = self._held_idle_locked()
                if held:
                    self._release_held_locked(held[0], "slot needed for a spare")
                return
            for key in list(quota):                     # the most recent variant first
                while have[key] < quota[key] and self._live_locked() < self.max_procs:
                    try:
                        spares.append(self._spawn_locked(key, claimed=False))
                    except BridgeError as e:
                        self.last_error = str(e)
                        self._next_spawn_at = time.time() + 30
                        return
                    have[key] += 1

    def _on_init(self, p: _Proc) -> None:
        self.stats["cli_conversations_created"] += 1
        self._log_id(p.conversation_id, "created")
        with self._cond:
            self._spawn_failures = 0
            self._next_spawn_at = 0.0
            self._cond.notify_all()

    def _on_exit(self, p: _Proc) -> None:
        with self._cond:
            if p in self._procs:
                self._procs.remove(p)
            failed_start = p.init is None and p.state not in ("killed", "closing")
            p.state = "exited"
            if failed_start:
                self._spawn_failures += 1
                self._next_spawn_at = time.time() + min(120.0, 5.0 * 2 ** min(self._spawn_failures, 5))
                self.last_error = f"agy exited before it was ready: {p.error_text()}"
            self._cond.notify_all()
        keep_log = failed_start or p.keep_log
        if not keep_log:
            try:
                os.remove(p.log_path)
            except OSError:
                pass
        else:
            self._prune_logs()
        if not self._stop.is_set():
            threading.Thread(target=self._replenish, daemon=True).start()

    def _prune_logs(self, keep: int = 20) -> None:
        try:
            logs = sorted((os.path.join(self.log_dir, f) for f in os.listdir(self.log_dir) if f.endswith(".log")),
                          key=os.path.getmtime)
            live = {p.log_path for p in list(self._procs)}
            for path in [x for x in logs if x not in live][:-keep]:
                os.remove(path)
        except OSError:
            pass

    def _log_id(self, cid: Optional[str], event: str) -> None:
        path = os.environ.get("GEMINI_GATEWAY_CASCADE_LOG")
        if not path or not cid:
            return
        try:
            with open(path, "a") as f:
                f.write(f"agy:{cid}\t{event}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        except OSError:
            pass

    def _janitor_loop(self) -> None:
        while not self._stop.wait(self.janitor_interval):
            try:
                self.purge_expired_conversations()
                if not self.ready and time.time() - self._last_verify_try > self.retry_interval:
                    self._setup()                              # version + models + agent check, from scratch
                with self._lock:
                    kept = set(self.conversations)
                with self._cond:
                    now = time.time()
                    for p in list(self._procs):
                        if not p.claimed and p.state == "ready" and now - p.created > self.spare_max_age:
                            self._retire_locked(p, "aged spare")
                        elif p.state == "held" and (now - p.last_used > self.hold_idle_s
                                                    or (p.conv_id not in kept and now - p.last_used > 5.0)):
                            self._release_held_locked(p, "idle conversation process")
                    h = self._host
                    for s in list(h.sessions.values()) if h is not None else []:
                        if s.state == "held" and (now - s.last_used > self.hold_idle_s
                                                  or (s.conv_id not in kept and now - s.last_used > 5.0)):
                            self._release_held_locked(s, "idle conversation session")
                self._replenish()
                self._prewarm_host()                           # restart a dead acp host before a request needs it
            except Exception as e:                           # the janitor must never die
                self.last_error = f"janitor: {e}"

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop.set()
        h = self._host
        if h is not None:
            for s in list(h.sessions.values()):
                s.kill("gateway shutdown")
            h.stop()
            try:
                h.popen.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                h.stop(hard=True)
        with self._cond:
            procs = list(self._procs)
        for p in procs:
            if p.turn_started or p.init is None:
                p.kill("gateway shutdown", keep_log=False)
            else:
                p.finish()
        end = time.time() + timeout
        for p in procs:
            try:
                p.popen.wait(timeout=max(0.1, end - time.time()))
            except subprocess.TimeoutExpired:
                p.kill("gateway shutdown", hard=True)

    def pool_status(self) -> Dict[str, Any]:
        if self.transport == "acp":
            h = self._host
            hd = h.describe() if h is not None and h.alive() else None
            return {"transport": "acp", "pool_size": 0, "max_procs": self.max_procs,
                    "processes": [hd] if hd else [], "spares_ready": 1 if hd and hd["state"] == "ready" else 0,
                    "busy": hd["sessions_busy"] if hd else 0, "held": hd["sessions_held"] if hd else 0,
                    "helpers": self._helpers, "max_sessions": self._acp_max_sessions,
                    "host_restarts": max(0, self._host_seq - 1), "spare_model": None, "spare_models": [],
                    "spawn_failures": self._host_failures}
        with self._cond:
            procs = [p.describe() for p in self._procs]
            helpers = self._helpers
        return {"pool_size": self.pool_size, "max_procs": self.max_procs, "processes": procs,
                "spares_ready": sum(1 for p in procs if p["state"] == "ready" and not p["claimed"]),
                "busy": sum(1 for p in procs if p["claimed"] and p["state"] in ("busy", "starting")),
                "held": sum(1 for p in procs if p["state"] == "held"),
                "helpers": helpers, "spare_model": self._spare_key, "spare_models": list(self._spare_keys),
                "spawn_failures": self._spawn_failures}

    def health(self) -> Dict[str, Any]:
        pool = self.pool_status()
        rss = round(sum(p["rss_mb"] for p in pool["processes"]), 1)
        fails = self._spawn_failures + self._host_failures
        status = "healthy" if self.ready and fails < 3 else ("starting" if not self.started_at else "degraded")
        return {
            "status": status,
            "backend": "agy",
            "transport": self.transport,
            "bridge_connected": bool(self.ready and fails < 3),
            "cli": {"path": self.agy_path, "version": self.version, "sandbox": self.sandbox},
            "agent": {"name": AGENT_NAME, "verified": self.verified, "workspace": self.workspace,
                      "tools": "none (tools: [], excludeDefaultComponents, deny-all PreToolUse hook)",
                      "hook_denied_tool_calls": self.denied_tool_calls()},
            "effort_default": self.default_effort,
            "model_default": self.default_model,
            "pool": pool,
            "backend_rss_mb": rss,
            "language_server_port": None,
            "language_server_pid": None,
            "agent_mode": "tool_free",
            "agent_tools": "disabled",
            "cascade_stats": dict(self.stats),
            "kept_conversations": len(self.conversations),
            "session_processes": {"enabled": self.hold, "idle_release_s": self.hold_idle_s, "held": pool["held"]},
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------ conversations (kept in the gateway)
    def conversation_ttl(self) -> float:
        return _env_float("GEMINI_GATEWAY_CONVERSATION_TTL_S", 3600.0)

    def _drop_procs(self, convs: List[Dict[str, Any]], why: str) -> None:
        with self._cond:
            for c in convs:
                p = c.get("proc")
                if p is not None:
                    self._release_held_locked(p, why)

    def end_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            conv = self.conversations.pop(conversation_id, None)
        if conv is not None:
            self._drop_procs([conv], "conversation ended")
        return conv is not None

    def purge_expired_conversations(self) -> int:
        ttl, now = self.conversation_ttl(), time.time()
        with self._lock:
            expired = [c for c, v in self.conversations.items() if not v.get("busy") and now - v["last_used"] > ttl]
            gone = [self.conversations.pop(c) for c in expired]
        self._drop_procs(gone, "conversation expired")
        return len(expired)

    def close_all_conversations(self) -> int:
        with self._lock:
            gone = list(self.conversations.values())
            self.conversations.clear()
        self._drop_procs(gone, "gateway shutdown")
        return len(gone)

    def conversation_info(self, conversation_id: str) -> Dict[str, Any]:
        """/api/conversations row extras: whether a warm agy process is held for the conversation."""
        c = self.conversations.get(conversation_id) or {}
        p = c.get("proc")
        held = p is not None and p.state in ("held", "busy") and p.alive()
        return {"process": "held" if held else "none", "turns": len(c.get("turns") or []),
                "model": (p.key if held else None)}

    # ------------------------------------------------------------------ generation
    def generate(self, prompt: str, model_id: Optional[str] = None, system_instruction: Optional[str] = None,
                 conversation_id: Optional[str] = None, timeout_secs: Optional[float] = None,
                 ide_agent: bool = False, keep_conversation: bool = False, effort: Optional[str] = None,
                 images: Optional[List[Dict[str, Any]]] = None, media: Optional[List[Dict[str, Any]]] = None,
                 **_ignored) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for ev in self.iter_generate(prompt, model_id, system_instruction, conversation_id, timeout_secs,
                                     ide_agent=ide_agent, keep_conversation=keep_conversation, effort=effort,
                                     images=images or media):
            if ev["type"] == "done":
                result = ev["result"]
        return result

    def iter_generate(self, prompt: str, model_id: Optional[str] = None, system_instruction: Optional[str] = None,
                      conversation_id: Optional[str] = None, timeout_secs: Optional[float] = None,
                      ide_agent: bool = False, keep_conversation: bool = False,
                      heartbeat: Optional[float] = None, effort: Optional[str] = None,
                      images: Optional[List[Dict[str, Any]]] = None, media: Optional[List[Dict[str, Any]]] = None,
                      **_ignored) -> Iterator[Dict[str, Any]]:
        """Yields {"type": "delta", "text"} while the answer arrives ({"type": "ping"} after `heartbeat` s without
        news), then {"type": "done", "result": {...}}.  No "thinking" events: agy exposes only a thinking token count.
        Raises the bridge errors (tool step -> BridgeToolBlockedError, etc.); closing the generator early kills the
        process of the turn."""
        if ide_agent:
            raise BridgeRequestError("ide_agent=true needs the IDE backend (start the gateway with --backend ide)")
        if not self.ready:
            raise BridgeConnectionError(self.last_error or "agy backend not ready")
        t0 = time.perf_counter()
        timeout = float(timeout_secs if timeout_secs is not None else _env_float("GEMINI_GATEWAY_TIMEOUT_S", 180.0))
        deadline = time.time() + timeout
        self.purge_expired_conversations()
        self.stats["requests"] += 1

        conv: Optional[Dict[str, Any]] = None
        history: List[Tuple[str, str]] = []
        if conversation_id:
            with self._lock:
                conv = self.conversations.get(conversation_id)
                if conv is not None:
                    if conv.get("busy"):
                        raise BridgeConversationBusyError(
                            f"conversation {conversation_id} already has a turn in progress")
                    conv["busy"] = True
            if conv is None:
                raise BridgeRequestError(
                    f"unknown conversation_id {conversation_id!r}: only conversations started by this gateway with "
                    "keep_conversation=true (and not yet ended or expired) can be continued")
            system_changed = bool(system_instruction) and system_instruction != conv["system"]
            if system_instruction:
                conv["system"] = system_instruction
            system_instruction = conv["system"]
            history = list(conv["turns"])
            model_id = model_id or conv["model"]
            effort = effort or conv.get("effort")

        outcome = "error"
        attempt = 0
        info: Dict[str, Any] = {"model": None, "warm": None}
        held: Optional[_Proc] = None                  # the conversation's warm process, when it can take this turn
        try:
            slug, eff = self._resolve(model_id, effort)
            info["model"] = slug
            hold = self.hold and (conv is not None or keep_conversation)
            if conv is not None and conv.get("proc") is not None:
                p = conv["proc"]
                with self._cond:
                    if p.state == "held" and p.alive() and p.key == slug and not system_changed:
                        p.state = "busy"                  # claimed under the pool lock: no eviction races it
                        held = p
                    else:
                        conv["proc"] = None
                        self._release_held_locked(p, "model, effort or system text changed")
            session = "held" if held is not None else ("replay" if history else "new")
            info["session"] = session
            if held is not None:
                message = build_continue_message(prompt)
                self.stats["session_warm_turns"] += 1
            else:
                message = build_message(system_instruction, history, prompt)
                if history:
                    self.stats["session_replays"] += 1
            while True:
                attempt += 1
                streamed = {"any": False}
                turn = self._run_turn(message, slug, deadline, timeout, heartbeat, t0, info, streamed,
                                      proc=held, hold=hold, images=images or media)
                try:
                    for ev in turn:
                        if ev["type"] == "done":
                            text, usage, proc_cid, timing = ev["text"], ev["usage"], ev["cid"], ev["timing"]
                            resp_id = ev.get("rid") or proc_cid
                            suppressed_tool = ev.get("suppressed")
                            break
                        yield ev
                    break
                except AgyProcessDiedError:
                    # Crash / OOM kill of the process before a result: nothing was answered, so if nothing was
                    # streamed yet, run the message once more on a fresh process (a held process's conversation
                    # is replayed there from the stored transcript).
                    if streamed["any"] or attempt > self.crash_retries or time.time() >= deadline:
                        raise
                    self.stats["crash_retries"] += 1
                    if held is not None:
                        held, session = None, "replay"
                        message = build_message(system_instruction, history, prompt)
                except BridgeToolBlockedError:
                    # The model reached for a built-in tool (in practice only `manage_task` is visible to it).  The
                    # process was killed before anything ran.  If nothing was streamed yet, retry once on a fresh
                    # process with an explicit reminder; otherwise (or on a second attempt) report it (HTTP 422).
                    if streamed["any"] or attempt > self.tool_retries or time.time() >= deadline:
                        raise
                    self.stats["tool_retries"] += 1
                    held = None
                    session = "replay" if history else "new"
                    message = build_message(system_instruction, history, prompt, retry_note=True)
                finally:
                    turn.close()                       # holds / finishes (after done) or kills (otherwise) the process
            kept_proc = ev.get("proc")

            keep = conv is not None or keep_conversation
            cid = conversation_id
            with self._lock:
                if conv is not None:
                    conv["turns"].append((prompt, text))
                    conv.update(model=model_id, effort=effort, last_used=time.time(), proc=kept_proc)
                elif keep_conversation:
                    cid = f"agyconv-{uuid.uuid4().hex[:16]}"
                    self.conversations[cid] = {"system": system_instruction, "turns": [(prompt, text)],
                                               "model": model_id, "effort": effort, "ide_agent": False,
                                               "last_used": time.time(), "busy": False, "proc": kept_proc}
            if kept_proc is not None:
                kept_proc.conv_id = cid
            in_tok, out_tok = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            th_tok = int(usage.get("thinking_tokens", 0))
            self.stats["completed"] += 1
            outcome = "ok"
            timing["attempts"] = attempt
            result = {
                "id": f"gen-{(proc_cid or uuid.uuid4().hex)[:12]}",
                "model": model_id or self.default_model,
                "resolved_model": slug,
                "effort": eff,
                "backend": "agy",
                "mode": "tool_free",
                "text": text,
                "thinking": None,
                "conversation_id": cid if keep else None,
                "conversation_persisted": keep,
                "session_id": proc_cid,
                "response_id": resp_id,
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok, "thinking_tokens": th_tok,
                          "response_tokens": max(0, out_tok - th_tok) if th_tok <= out_tok else out_tok,
                          "cache_read_tokens": int(usage.get("cache_read_tokens", 0))},
                "timing": timing,
                "session": {"process": session, "held_after": kept_proc is not None},
                "suppressed_tool_call": suppressed_tool,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            info.update(timing=timing, usage=result["usage"])
            yield {"type": "done", "result": result}
        except GeneratorExit:
            if outcome != "ok":
                outcome = "cancelled"
                self.stats["cancelled"] += 1
            raise
        except BridgeToolBlockedError:
            outcome = "tool_blocked"
            self.stats["errors"] += 1
            raise
        except BridgeError as e:
            outcome = type(e).__name__
            self.stats["errors"] += 1
            raise
        finally:
            if conv is not None:
                with self._lock:
                    conv["busy"] = False
                    conv["last_used"] = time.time()
            self._log_request(outcome, attempt, info, t0)

    def _run_turn_acp(self, message: str, slug: str, deadline: float, timeout: float, heartbeat: Optional[float],
                      t0: float, info: Dict[str, Any], streamed: Dict[str, bool], sess: Optional[_AcpSession],
                      hold: bool, images: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
        """One attempt as one ACP session on the shared host (`sess`: a kept conversation's held session).  Same
        events and guarantees as the stream-json _run_turn: any tool call or agent->client request cancels the
        turn at once (nothing is ever approved), the input-token guard applies to a session's first turn."""
        finished = False
        got_slot = False
        base_tokens = 0
        try:
            if not self._acp_sem.acquire(timeout=max(0.0, deadline - time.time())):
                self.stats["timeouts"] += 1
                raise BridgeTimeoutError(f"all {self._acp_max_sessions} agy acp sessions are busy "
                                         "(GEMINI_GATEWAY_AGY_ACP_MAX_SESSIONS)")
            got_slot = True
            if sess is None:
                host, warm = self._get_host(deadline)
                t_acq = time.perf_counter()
                sess = host.new_session(slug, deadline)
            else:
                warm = True
                base_tokens = sess.ctx_tokens
                sess.drain()
                t_acq = time.perf_counter()
            info["warm"] = warm
            turn_no = sess.turns + 1
            self.stats["warm_hits" if warm else "cold_starts"] += 1
            t_ready = time.perf_counter()
            sess.prompt(message, images=images)
            t_sent = time.perf_counter()

            parts: List[str] = []
            first_text: Optional[float] = None
            suppressed: Optional[str] = None
            last_yield = time.time()
            while True:
                rem = deadline - time.time()
                if rem <= 0:
                    self.stats["timeouts"] += 1
                    raise BridgeTimeoutError(f"Timed out after {timeout:.0f}s waiting for model response")
                ev = sess.next_event(min(rem, heartbeat) if heartbeat else min(rem, 5.0))
                if heartbeat and time.time() - last_yield >= heartbeat:
                    last_yield = time.time()
                    yield {"type": "ping"}
                if ev is None:
                    continue
                if ev.get("__eof__"):
                    rc = sess.host.returncode
                    how = f"killed by signal {-rc}" if rc is not None and rc < 0 else sess.host.error_text()
                    raise AgyProcessDiedError(f"agy acp exited during the turn ({how})")
                tool = None
                if ev.get("__agent_request__"):
                    tool = ev.get("tool") or ev["__agent_request__"]
                else:
                    u = ev.get("update") or {}
                    kind = u.get("sessionUpdate")
                    if kind in ("tool_call", "tool_call_update"):
                        tool = u.get("title") or u.get("kind") or kind
                    elif kind == "agent_message_chunk":
                        c = u.get("content") or {}
                        d = c.get("text") if isinstance(c, dict) else None
                        if isinstance(d, str) and d:
                            parts.append(d)
                            if first_text is None and d.strip():
                                first_text = time.perf_counter()
                            last_yield = time.time()
                            streamed["any"] = True
                            yield {"type": "delta", "text": d}
                        continue
                    elif "__done__" not in ev:
                        continue                         # thoughts (not exposed), usage, config, commands, info
                if tool is not None:
                    sess.kill("tool step")                   # session/cancel first; nothing was approved
                    self.stats["tool_steps_blocked"] += 1
                    self._debug_dump("tool_blocked", {"model": slug, "streamed": "".join(parts), "tool": tool,
                                                      "message": message})
                    if ("manage_task" in str(tool) and self.tool_after_text == "finish"
                            and "".join(parts).strip()):
                        self.stats["tool_calls_suppressed"] += 1
                        suppressed = "manage_task"
                        text = "".join(parts).strip()
                        usage: Dict[str, int] = {}
                    else:
                        raise BridgeToolBlockedError(
                            f"blocked: the agy agent attempted a tool action ({tool}); the turn was cancelled and "
                            "nothing was approved")
                else:
                    msg = ev["__done__"]
                    if msg.get("__eof__"):
                        raise AgyProcessDiedError(f"agy acp exited during the turn ({sess.host.error_text()})")
                    if "error" in msg:
                        err = msg.get("error") or {}
                        raise BridgeModelError(f"agy error: {err.get('message') or err}")
                    r = msg.get("result") or {}
                    stop = r.get("stopReason") or "end_turn"
                    if stop in ("cancelled", "refusal"):
                        raise BridgeModelError(f"agy turn ended with stopReason={stop}")
                    text = "".join(parts).strip()
                    if not text:
                        raise BridgeModelError("agy returned an empty response")
                    ru = r.get("usage") or {}
                    usage = {"input_tokens": int(ru.get("inputTokens") or 0),
                             "output_tokens": int(ru.get("outputTokens") or 0),
                             "thinking_tokens": int(ru.get("thoughtTokens") or 0),
                             "cache_read_tokens": int(ru.get("cachedReadTokens") or 0)}
                    if base_tokens == 0 and not images and usage["input_tokens"] - len(message) / 3.0 > self.max_overhead_tokens:
                        self.stats["fallback_refusals"] += 1
                        raise BridgeError(f"agy used {usage['input_tokens']} input tokens for a {len(message)}-char "
                                          "message: the gateway agent was probably not applied; result discarded")
                finished = suppressed is None
                kept = None
                if finished and hold and sess.alive():
                    with self._cond:
                        sess.state = "held"
                        sess.turns += 1
                        sess.chars += len(message) + len(text)
                        sess.ctx_tokens = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
                        sess.last_used = time.time()
                        kept = sess
                now = time.perf_counter()
                timing = {"warm_process": warm, "transport": "acp", "acquire_ms": round((t_acq - t0) * 1000, 1),
                          "ready_ms": round((t_ready - t0) * 1000, 1),
                          "first_text_ms": round((first_text - t0) * 1000, 1) if first_text else None,
                          "model_ms": round((now - t_sent) * 1000, 1)}
                yield {"type": "done", "text": text, "usage": usage, "cid": sess.sid, "timing": timing,
                       "rid": f"{sess.sid}:{turn_no}", "suppressed": suppressed, "proc": kept}
                return
        finally:
            if got_slot:
                self._acp_sem.release()
            if sess is not None:
                if finished:
                    if sess.state != "held":
                        sess.finish()
                else:
                    sess.kill("cancelled or failed")

    def _log_request(self, outcome: str, attempts: int, info: Dict[str, Any], t0: float) -> None:
        """One line per request on stderr (no content): model, warm/cold, timings, tokens, outcome."""
        if os.environ.get("GEMINI_GATEWAY_AGY_REQUEST_LOG", "1") == "0":
            return
        tm, u = info.get("timing") or {}, info.get("usage") or {}
        try:
            print(f"[agy] {time.strftime('%H:%M:%S')} {outcome} model={info.get('model')} warm={info.get('warm')} "
                  f"session={info.get('session')} "
                  f"attempts={attempts} acquire={tm.get('acquire_ms')}ms ready={tm.get('ready_ms')}ms "
                  f"first_text={tm.get('first_text_ms')}ms total={round((time.perf_counter() - t0) * 1000)}ms "
                  f"in={u.get('input_tokens')} out={u.get('output_tokens')} think={u.get('thinking_tokens')}",
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def _debug_dump(self, kind: str, data: Dict[str, Any]) -> None:
        """Opt-in diagnostics ($GEMINI_GATEWAY_AGY_DEBUG_DIR, off by default): one JSON file per blocked turn,
        INCLUDING the request text; for local debugging only."""
        d = os.environ.get("GEMINI_GATEWAY_AGY_DEBUG_DIR")
        if not d:
            return
        try:
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=1, default=str)
        except OSError:
            pass

    def _run_turn(self, message: str, slug: str, deadline: float, timeout: float, heartbeat: Optional[float],
                  t0: float, info: Dict[str, Any], streamed: Dict[str, bool], proc: Optional["_Proc"] = None,
                  hold: bool = False, images: Optional[List[Dict[str, Any]]] = None) -> Iterator[Dict[str, Any]]:
        """One attempt on one process: `proc` (a conversation's held process, already claimed as "busy") or one
        from the pool.  Yields delta / ping events, then {"type": "done", text, usage, cid, timing, proc}.  After a
        good result the process is held for its conversation when `hold` (proc is then the held process), else
        finished (stdin closed); it is killed in every other case."""
        if self.transport == "acp":
            yield from self._run_turn_acp(message, slug, deadline, timeout, heartbeat, t0, info, streamed, proc, hold, images=images)
            return
        finished = False
        base_chars = 0
        base_tokens = 0
        try:
            if proc is None:
                proc, warm = self._acquire(slug, deadline)
            else:
                warm = True
                base_chars = proc.chars
                base_tokens = proc.ctx_tokens
                proc.drain()
            info["warm"] = warm
            t_acq = time.perf_counter()
            if not proc.wait_init(deadline):
                if proc.alive():
                    self.stats["timeouts"] += 1
                    raise BridgeTimeoutError(f"agy did not become ready within {timeout:.0f}s")
                raise AgyProcessDiedError(f"agy exited before it was ready: {proc.error_text()}")
            if proc.fallback_detected() or (proc.init or {}).get("agent") not in (None, AGENT_NAME):
                self.stats["fallback_refusals"] += 1
                self.ready = self.verified = False
                self.last_error = "agy did not load the gateway agent (fell back to the default agent); disabled " \
                                  "until the agent check passes again"
                proc.kill("agent fallback", hard=True)
                raise BridgeError(self.last_error)
            t_ready = time.perf_counter()
            proc.send(message)
            t_sent = time.perf_counter()

            parts: List[str] = []
            usage: Dict[str, int] = {}
            first_text: Optional[float] = None
            resp_done = False                      # an agent_response step reached DONE (its text is complete)
            suppressed: Optional[str] = None
            last_yield = time.time()
            while True:
                rem = deadline - time.time()
                if rem <= 0:
                    self.stats["timeouts"] += 1
                    raise BridgeTimeoutError(f"Timed out after {timeout:.0f}s waiting for model response")
                wait = min(rem, heartbeat) if heartbeat else min(rem, 5.0)
                ev = proc.next_event(wait)
                if heartbeat and time.time() - last_yield >= heartbeat:
                    last_yield = time.time()
                    yield {"type": "ping"}
                if ev is None:
                    continue
                et = ev.get("event")
                if et == "__eof__":
                    # The process ended without a result.  Only a failure agy itself reported as non-retryable
                    # (AGY_ERROR with retryable=false) is a model error (400); a signal (SIGKILL by the OOM killer,
                    # ...), an exit without AGY_ERROR or a retryable AGY_ERROR is transient (503, and retried once
                    # on a fresh process when nothing was streamed yet).
                    err = proc.agy_error()
                    msg = proc.error_text()
                    rc = proc.returncode
                    if err is None or err.get("retryable") or (rc is not None and rc < 0):
                        how = f"killed by signal {-rc}" if rc is not None and rc < 0 else msg
                        raise AgyProcessDiedError(f"agy exited during the turn ({how})")
                    raise BridgeModelError(f"agy exited during the turn: {msg}")
                if et == "step_update":
                    su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else {}
                    st = su.get("step_type")
                    if st not in SAFE_STEP_TYPES or su.get("tool_info") or su.get("subagent_info"):
                        proc.kill("tool step", hard=True)          # before anything else; nothing is approved
                        self.stats["tool_steps_blocked"] += 1
                        tool = su.get("tool_name") or (su.get("tool_info") or {}).get("name") or "?"
                        self._debug_dump("tool_blocked", {"model": slug, "streamed": "".join(parts), "step": su,
                                                          "message": message})
                        if (st == "tool" and tool == "manage_task" and self.tool_after_text == "finish"
                                and resp_done and "".join(parts).strip()):
                            # The model finished a text reply, then reached for manage_task (seen: "wait for the
                            # results" after writing text-protocol tool_call blocks).  The process is already dead
                            # and nothing ran; the finished text is the reply.
                            self.stats["tool_calls_suppressed"] += 1
                            suppressed = tool
                            ev = {"event": "result", "result": {"status": "SUCCESS", "response": "".join(parts)}}
                            et = "result"
                        else:
                            raise BridgeToolBlockedError(
                                f"blocked: the agy agent attempted a tool action ({st}: {tool}); the process was "
                                "killed and nothing was approved")
                    if st == "agent_response":
                        d = su.get("text_delta")
                        if isinstance(d, str) and d:
                            parts.append(d)
                            if first_text is None and d.strip():
                                first_text = time.perf_counter()
                            last_yield = time.time()
                            streamed["any"] = True
                            yield {"type": "delta", "text": d}
                        u = su.get("usage")
                        if su.get("state") == "DONE":
                            resp_done = True
                            if isinstance(u, dict):
                                for k, v in u.items():
                                    if isinstance(v, (int, float)):
                                        usage[k] = usage.get(k, 0) + int(v)
                    if suppressed is None:
                        continue
                if et == "result":
                    r = ev.get("result") if isinstance(ev.get("result"), dict) else {}
                    if r.get("status") != "SUCCESS":
                        raise BridgeModelError(f"agy error: {r.get('error') or 'turn failed'}")
                    joined = "".join(parts)
                    text = (r.get("response") if isinstance(r.get("response"), str) else joined).strip() \
                        or joined.strip()
                    if not text:
                        raise BridgeModelError("agy returned an empty response")
                    if not usage and not base_chars and isinstance(r.get("usage"), dict):   # (cumulative per process)
                        usage = {k: int(v) for k, v in r["usage"].items() if isinstance(v, (int, float))}
                    in_tok = int(usage.get("input_tokens", 0))
                    # The guard catches a process that runs without the tool-free agent (its default prompt costs
                    # ~12k+ tokens); that is a property of the process, checked on its first turn.  A held process
                    # passed it already, and its input also holds the conversation so far (text, earlier reasoning,
                    # per-step recounts) that no character count predicts, so its later turns are not re-judged.
                    held_turn = base_chars > 0 or base_tokens > 0
                    if not held_turn and in_tok - len(message) / 3.0 > self.max_overhead_tokens:
                        self.stats["fallback_refusals"] += 1
                        raise BridgeError(f"agy used {in_tok} input tokens for a {len(message)}-char message: "
                                          "the gateway agent was probably not applied; result discarded")
                    finished = suppressed is None           # a suppressed turn's process was already killed
                    kept = None
                    if finished and hold:
                        with self._cond:
                            if proc.state == "busy" and proc.alive():
                                proc.state, proc.claimed = "held", True
                                proc.chars = base_chars + len(message) + len(text)
                                proc.ctx_tokens = in_tok + int(usage.get("output_tokens", 0)) \
                                    + int(usage.get("thinking_tokens", 0))
                                proc.turns += 1
                                proc.last_used = time.time()
                                kept = proc
                            self._cond.notify_all()
                    now = time.perf_counter()
                    timing = {"warm_process": warm, "acquire_ms": round((t_acq - t0) * 1000, 1),
                              "ready_ms": round((t_ready - t0) * 1000, 1),
                              "first_text_ms": round((first_text - t0) * 1000, 1) if first_text else None,
                              "model_ms": round((now - t_sent) * 1000, 1)}
                    yield {"type": "done", "text": text, "usage": usage, "cid": proc.conversation_id,
                           "timing": timing, "suppressed": suppressed, "proc": kept}
                    return
                # repeated init / unknown events: ignore
        finally:
            if proc is not None:
                if finished:
                    if proc.state != "held":
                        proc.finish()
                else:
                    proc.kill("cancelled or failed")
