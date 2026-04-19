"""LLM 交互 JSON 日志

通过猴子补丁 litellm.acompletion，把每次与大模型的交互以 JSON Lines
写入 log/llm.jsonl。每次调用生成一个 request_id，入参和出参共用同一
request_id，方便排查问题。

- 入参记录 type=request：model、messages、tools、温度、tool_choice 等
- 出参记录 type=response：stream=False 时直接落整份响应；stream=True 时
  在流结束后落聚合结果（content、reasoning_content、tool_calls、usage）。
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

# 注意：litellm 首次 import ~6s，放到 install() 内按需加载，避免拖慢首屏启动

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_logger() -> logging.Logger:
    logger = logging.getLogger("llm_io")
    if logger.handlers:
        return logger
    logger.propagate = False
    logger.setLevel(logging.INFO)

    log_dir = _PROJECT_ROOT / (os.getenv("LOG_DIR") or "log")
    log_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = int(os.getenv("LLM_LOG_MAX_BYTES") or 10 * 1024 * 1024)
    backup = int(os.getenv("LLM_LOG_BACKUP_COUNT") or 5)
    fh = RotatingFileHandler(
        log_dir / "llm.jsonl", maxBytes=max_bytes, backupCount=backup, encoding="utf-8",
    )
    # 只输出 JSON 原文，不附加 logging 前缀
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    return logger


_log = _make_logger()


def _safe_dump(obj: Any) -> Any:
    """尽量把 pydantic/dataclass 对象转成可 JSON 序列化的结构。"""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_safe_dump(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_dump(v) for k, v in obj.items()}
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump()
        except Exception:
            pass
    return str(obj)


def _write(entry: dict) -> None:
    try:
        _log.info(json.dumps(entry, ensure_ascii=False, default=str))
    except Exception:
        # 日志失败不能影响主流程
        pass


_installed = False


def install() -> None:
    """安装 litellm.acompletion 的日志包装。幂等。"""
    global _installed
    if _installed:
        return
    _installed = True

    import litellm  # 延迟导入，避免模块 import 时即加载 ~6s

    orig = litellm.acompletion

    async def wrapped(*args: Any, **kwargs: Any):
        request_id = uuid.uuid4().hex[:12]
        start = time.time()
        _write({
            "type": "request",
            "request_id": request_id,
            "ts": start,
            "model": kwargs.get("model"),
            "stream": bool(kwargs.get("stream")),
            "messages": _safe_dump(kwargs.get("messages")),
            "tools": _safe_dump(kwargs.get("tools")),
            "tool_choice": _safe_dump(kwargs.get("tool_choice")),
            "temperature": kwargs.get("temperature"),
            "top_p": kwargs.get("top_p"),
            "max_tokens": kwargs.get("max_tokens"),
            "reasoning_effort": kwargs.get("reasoning_effort"),
            "response_format": _safe_dump(kwargs.get("response_format")),
        })

        try:
            ret = await orig(*args, **kwargs)
        except Exception as e:
            _write({
                "type": "response",
                "request_id": request_id,
                "ts": time.time(),
                "duration": round(time.time() - start, 3),
                "error": repr(e),
            })
            raise

        if kwargs.get("stream"):
            return _wrap_stream(ret, request_id, start, kwargs.get("model"))

        _write({
            "type": "response",
            "request_id": request_id,
            "ts": time.time(),
            "duration": round(time.time() - start, 3),
            "model": kwargs.get("model"),
            "stream": False,
            "response": _safe_dump(ret),
        })
        return ret

    litellm.acompletion = wrapped  # type: ignore[assignment]


def _wrap_stream(stream: Any, request_id: str, start: float, model: Any):
    """包装流式响应，聚合内容并在结束时落一条 response 日志。"""

    log_raw = (os.getenv("LLM_LOG_RAW_CHUNKS") or "").lower() in {"1", "true", "yes"}

    async def gen():
        raw_chunks: list[Any] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, str]] = {}
        usage: Any = None
        finish_reason: Any = None
        error: str | None = None
        try:
            async for chunk in stream:
                try:
                    d = chunk.model_dump() if hasattr(chunk, "model_dump") else dict(chunk)
                except Exception:
                    d = {}
                if log_raw:
                    raw_chunks.append(d)

                for choice in (d.get("choices") or []):
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    for tc in (delta.get("tool_calls") or []):
                        idx = tc.get("index", 0)
                        slot = tool_calls_acc.setdefault(
                            idx, {"id": "", "name": "", "arguments": ""},
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                if d.get("usage"):
                    usage = d["usage"]

                yield chunk
        except Exception as e:
            error = repr(e)
            raise
        finally:
            entry: dict[str, Any] = {
                "type": "response",
                "request_id": request_id,
                "ts": time.time(),
                "duration": round(time.time() - start, 3),
                "model": model,
                "stream": True,
                "finish_reason": finish_reason,
                "usage": _safe_dump(usage),
                "content": "".join(content_parts),
                "reasoning_content": "".join(reasoning_parts),
                "tool_calls": list(tool_calls_acc.values()) if tool_calls_acc else None,
            }
            if error:
                entry["error"] = error
            if log_raw:
                entry["chunks"] = raw_chunks
            _write(entry)

    return gen()
