import os
import random
import re
import time
import math
import base64
from io import BytesIO
from litellm import completion
import numpy as np
from PIL import Image, ImageDraw


import atexit
import threading
from types import SimpleNamespace

_CALL_LOG_LOCAL = threading.local()


def start_call_recording() -> None:
    """Begin recording call_llm_api invocations on the current thread."""
    _CALL_LOG_LOCAL.active = True
    _CALL_LOG_LOCAL.calls = []


def drain_recorded_calls() -> list:
    """Return and clear recorded call_llm_api entries for the current step."""
    calls = getattr(_CALL_LOG_LOCAL, "calls", None)
    if not calls:
        return []
    out = list(calls)
    calls.clear()
    return out


def stop_call_recording() -> list:
    """Stop recording and return any remaining calls."""
    out = drain_recorded_calls()
    _CALL_LOG_LOCAL.active = False
    return out


def _extract_usage_tokens(response) -> tuple:
    """Extract (tokens_in, tokens_out) from a litellm/OpenAI or agy response."""
    if response is None:
        return None, None
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None, None
    if isinstance(usage, dict):
        tin = usage.get("prompt_tokens", usage.get("input_tokens"))
        tout = usage.get("completion_tokens", usage.get("output_tokens"))
    else:
        tin = getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", None))
        tout = getattr(usage, "completion_tokens", getattr(usage, "output_tokens", None))
    try:
        tin = int(tin) if tin is not None else None
    except (TypeError, ValueError):
        tin = None
    try:
        tout = int(tout) if tout is not None else None
    except (TypeError, ValueError):
        tout = None
    return tin, tout


def _record_call_entry(purpose, model_name, response, elapsed_s: float, retries: int, error: str = None) -> None:
    try:
        if not getattr(_CALL_LOG_LOCAL, "active", False):
            return
        tin, tout = _extract_usage_tokens(response)
        _CALL_LOG_LOCAL.calls.append({
            "purpose": purpose,
            "model": model_name,
            "tokens_in": tin,
            "tokens_out": tout,
            "time_s": round(float(elapsed_s), 2),
            "retries": int(retries),
            "error": error,
        })
    except Exception:
        pass


def retry_with_exponential_backoff(
    func,
    initial_delay: float = 1,
    exponential_base: float = 2,
    jitter: bool = True,
    max_retries: int = 8,
):
    """Retry a function with exponential backoff."""

    def wrapper(*args, **kwargs):
        # Initialize variables
        num_retries = 0
        delay = initial_delay
        t0 = time.perf_counter()
        purpose = kwargs.pop("_purpose", None)
        model_name = kwargs.get("model_name") or (args[0] if args else None)

        # Loop until a successful response or max_retries is hit or an exception is raised
        while True:
            try:
                res = func(*args, **kwargs)
                _record_call_entry(purpose, model_name, res, time.perf_counter() - t0, num_retries, None)
                return res
            # Raise exceptions for any errors not specified
            except Exception as e:
                err_lower = str(e).lower()
                if (
                    "rate limit" in err_lower
                    or "timed out" in err_lower
                    or "timeout" in err_lower
                    or "504" in err_lower
                    or "503" in err_lower
                    or "502" in err_lower
                    or "gateway" in err_lower
                    or "too many requests" in err_lower
                    or "forbidden for url" in err_lower
                    or "the maximum usage" in err_lower
                    or "server had an error" in err_lower
                    or "has no attribute 'upper'" in err_lower
                    or "internal" in err_lower
                    or "connection" in err_lower
                    or "overloaded" in err_lower
                ):
                    # Increment retries
                    num_retries += 1

                    # Check if max retries has been reached
                    if num_retries > max_retries:
                        print("Max retries reached. Exiting.")
                        _record_call_entry(purpose, model_name, None, time.perf_counter() - t0, num_retries, str(e))
                        return None

                    # Increment the delay
                    delay *= exponential_base * (1 + jitter * random.random())
                    print(f"Retrying in {delay:.1f} seconds for {str(e)}...")
                    # Sleep for the delay
                    time.sleep(delay)
                else:
                    print(f"Non-retryable error: {str(e)}")
                    _record_call_entry(purpose, model_name, None, time.perf_counter() - t0, num_retries, str(e))
                    return None

    return wrapper


def get_message_content(response) -> str:
    """Safely extract content or reasoning_content from a completion response."""
    if not response or not hasattr(response, "choices") or not response.choices:
        return ""
    message = response.choices[0].message
    content = getattr(message, "content", None)
    if not content:
        content = getattr(message, "reasoning_content", None)
    if not content:
        psf = getattr(message, "provider_specific_fields", {}) or {}
        if isinstance(psf, dict):
            content = psf.get("reasoning_content", None)
    if content is None:
        return ""
    return str(content).strip()

def requires_single_image_per_prompt(config: dict) -> bool:
    model_name = str(config.get("model_name", "")).lower()
    api_base = str(config.get("api_base", "")).lower()
    return (
        "integrate.api.nvidia.com" in api_base
        and "meta/llama-3.2-11b-vision-instruct" in model_name
    )


def encode_frame_contact_sheet(frames, timestamps) -> str:
    images = []
    for frame in frames:
        image = Image.fromarray(np.asarray(frame).astype(np.uint8))
        scale = 256 / min(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        images.append(image.resize(size, Image.BICUBIC))

    columns = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images) / columns)
    tile_width = images[0].width
    tile_height = images[0].height + 28
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, (image, timestamp) in enumerate(zip(images, timestamps)):
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height
        draw.rectangle((x, y, x + tile_width, y + 27), fill="black")
        draw.text((x + 6, y + 6), f"{float(timestamp):.1f}s", fill="white")
        sheet.paste(image, (x, y + 28))

    output = BytesIO()
    sheet.save(output, format="JPEG", quality=85)
    return base64.b64encode(output.getvalue()).decode("utf-8")


_AGY_BACKEND = None
_AGY_LOCK = threading.Lock()


def _get_agy_backend():
    global _AGY_BACKEND
    if _AGY_BACKEND is not None and _AGY_BACKEND.ready:
        return _AGY_BACKEND
    with _AGY_LOCK:
        if _AGY_BACKEND is not None and _AGY_BACKEND.ready:
            return _AGY_BACKEND
        import sys
        from pathlib import Path
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from cli_backend import AgyBackend
        backend = AgyBackend(transport="acp")
        if not backend.start():
            raise RuntimeError(f"Failed to start AgyBackend: {backend.last_error}")
        _AGY_BACKEND = backend
        atexit.register(backend.shutdown)
        return _AGY_BACKEND


def _call_agy_backend(model_name: str, messages: list, return_json: bool = False):
    slug = model_name[len("agy/"):].strip()
    system_parts = []
    convo_parts = []
    images = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        text_chunks = []
        if isinstance(content, str):
            text_chunks.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    text_chunks.append(str(item.get("text", "")))
                elif item.get("type") == "image_url":
                    url = str((item.get("image_url") or {}).get("url", ""))
                    if url.startswith("data:") and ";base64," in url:
                        header, b64 = url.split(";base64,", 1)
                        mime = header[5:] or "image/jpeg"
                        images.append({"data": b64, "mimeType": mime})
        joined = "\n".join(c for c in text_chunks if c).strip()
        if not joined:
            continue
        if role == "system":
            system_parts.append(joined)
        else:
            convo_parts.append((role, joined))

    system_text = "\n\n".join(system_parts) if system_parts else None
    if len(convo_parts) == 1 and convo_parts[0][0] == "user":
        prompt_text = convo_parts[0][1]
    else:
        prompt_text = "\n\n".join(f"[{r.upper()}]:\n{t}" for r, t in convo_parts)
    if return_json and "json" not in prompt_text.lower():
        prompt_text += "\n\nRespond with valid raw JSON only."

    backend = _get_agy_backend()
    res = backend.generate(
        prompt=prompt_text,
        model_id=slug,
        system_instruction=system_text,
        images=images or None,
        timeout_secs=300,
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=res.get("text", ""),
                    tool_calls=None,
                )
            )
        ],
        usage=res.get("usage", {}),
    )


@retry_with_exponential_backoff
def call_llm_api(
    model_name: str,
    messages: list,
    api_base: str,
    api_key: str = None,
    api_version: str = None,
    max_tokens: int = 32768,
    reasoning_effort: str = None,
    seed: int = 42,
    temperature: float = 1.0,
    tools: list = None,
    tool_choice: str = None,
    return_json: bool = False,
) -> dict:
    if str(model_name or "").strip().lower().startswith("agy/"):
        return _call_agy_backend(model_name.strip(), messages, return_json=return_json)
    if not api_key:
        api_key = (
            os.environ.get("NVIDIA_NIM_API")
            or os.environ.get("NVIDIA_API_KEYS")
            or os.environ.get("NVIDIA_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
    if api_key and "," in api_key:
        api_key = api_key.split(",")[0].strip()
    kwargs = {
        "model": model_name,
        "messages": messages,
        "api_base": api_base,
        "api_key": api_key,
        "api_version": api_version,
        "max_completion_tokens": max_tokens,
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": temperature,
        "tools": tools,
        "tool_choice": tool_choice,
        "response_format": {"type": "json_object"} if return_json else None,
        "timeout": 900,
        # Disable litellm's internal retries: retry_with_exponential_backoff
        # already retries 504/503/timeout errors with proper backoff. Without
        # this, litellm retries immediately (e.g. "Retrying in 3.3 seconds")
        # and hammers an overloaded gateway before our backoff kicks in.
        "num_retries": 0,
    }
    if (
        tool_choice == "required"
        and api_base
        and "integrate.api.nvidia.com" in api_base.lower()
        and "meta/llama-3.2-11b-vision-instruct" in model_name.lower()
    ):
        kwargs["tool_choice"] = "auto"
    if reasoning_effort is not None:
        if ("kimi" in model_name.lower() or "moonshot" in model_name.lower()) and reasoning_effort == "medium":
            reasoning_effort = "low"
        kwargs["reasoning_effort"] = reasoning_effort
    if "gpt-oss" in model_name.lower():
        kwargs["extra_body"] = kwargs.get("extra_body") or {}
        kwargs["extra_body"]["reasoning_format"] = "parsed"
        kwargs["extra_body"]["reasoning_effort"] = "low"

    try:
        return completion(**kwargs)
    except Exception as e:
        err_str = str(e).lower()
        if "tools" in kwargs and ("tool" in err_str or "invalid json" in err_str or "python_tag" in err_str or "validation error" in err_str or "extra_fields" in err_str):
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            try:
                return completion(**kwargs)
            except Exception:
                pass
        if "response_format" in kwargs and ("json" in err_str or "expecting property name" in err_str or "double quotes" in err_str or "extra_fields" in err_str):
            kwargs.pop("response_format", None)
            try:
                return completion(**kwargs)
            except Exception:
                pass
        if "reasoning_effort" in kwargs and ("thinking_effort" in err_str or "reasoning_effort" in err_str or "unsupported" in err_str):
            kwargs.pop("reasoning_effort", None)
            return completion(**kwargs)
        if "context length" in err_str or "contextwindowexceedederror" in err_str or "maximum context length" in err_str:
            cur_tokens = kwargs.get("max_completion_tokens") or 2048
            if cur_tokens > 768:
                kwargs["max_completion_tokens"] = max(512, cur_tokens // 2)
                try:
                    return completion(**kwargs)
                except Exception:
                    pass
        raise e



def load_subtitles(subtitle_path: str):
    """Parse SRT file and return list of {start_time, end_time, subtitle} dicts."""
    if subtitle_path is None or not os.path.exists(subtitle_path):
        return []
    with open(subtitle_path, "r", encoding="utf-8") as f:
        content = f.read()

    result = []
    # SRT format: index, HH:MM:SS,mmm --> HH:MM:SS,mmm, then text lines
    pattern = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
    )
    blocks = re.split(r"\n\n+", content.strip())

    def to_seconds(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    for block in blocks:
        match = pattern.search(block)
        if match:
            start = to_seconds(*match.groups()[:4])
            end = to_seconds(*match.groups()[4:8])
            text = block[match.end() :].strip().replace("\n", " ")
            result.append(
                {
                    "start_time": round(start, 1),
                    "end_time": round(end, 1),
                    "subtitle": text,
                }
            )
    return result


def convert_to_free_form_text_representation(
    history: list[dict], content_type: str = "caption"
) -> str:
    """
    This function will form the textual representation for the entire video to be used for QA.
    It gives a good structured representation of the entire video.
    JSON types of representations are good for outputs, but free-form/ semi-structured should be better for input.
    """
    free_form_text_representation = ""
    if len(history) == 0:
        return f"No {content_type} found."
    for i in history:
        if i[content_type] is None:
            continue
        x = ""
        start_time, end_time = i["start_time"], i["end_time"]
        x += f"**Timestamp**: {start_time}s - {end_time}s\n"
        x += f"**{content_type.capitalize()}**: {i[content_type]}\n"

        free_form_text_representation += f"{x}\n"
    return free_form_text_representation


def create_contact_sheet(frames: list, timestamps: list, max_cols: int = 2) -> Image.Image:
    """Combines multiple video frames into a single grid contact sheet with timestamp overlays."""
    if not frames:
        return Image.new("RGB", (384, 216), (0, 0, 0))

    num_frames = len(frames)
    cols = min(num_frames, max_cols)
    rows = math.ceil(num_frames / cols)

    target_w, target_h = 384, 216
    grid_w = cols * target_w
    grid_h = rows * target_h

    contact_sheet = Image.new("RGB", (grid_w, grid_h), (0, 0, 0))
    draw = ImageDraw.Draw(contact_sheet)

    for i, (frame, t_str) in enumerate(zip(frames, timestamps)):
        r = i // cols
        c = i % cols
        x_off = c * target_w
        y_off = r * target_h

        img = Image.fromarray(frame).resize((target_w, target_h), Image.Resampling.LANCZOS)
        contact_sheet.paste(img, (x_off, y_off))

        label_text = f" t={t_str} "
        draw.rectangle([x_off + 4, y_off + 4, x_off + 110, y_off + 24], fill=(0, 0, 0))
        draw.text((x_off + 8, y_off + 6), label_text, fill=(255, 255, 255))

    return contact_sheet