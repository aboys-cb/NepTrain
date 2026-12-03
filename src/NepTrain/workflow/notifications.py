"""Hardened Feishu webhook notifications.

Fixes:
- Redacts full webhook URL, URL path (/open-apis/bot/v2/hook/<TOKEN>), and token
  so urllib3 connection/timeout errors never leak secrets to logs or status.
- Reuses a single urllib3.PoolManager closed cleanly on shutdown.
- Uses a daemon background worker with a short 2s flush deadline so offline/air-gapped
  HPC nodes never hang 30-60s during ``workflow stop``.
- Writes notifications.json only when state actually changes.
- Uses local system timezone with explicit UTC offset instead of hardcoded Asia/Shanghai.
"""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import hmac
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlparse

import urllib3

from NepTrain.config.schema import FeishuConfig
from NepTrain.runtime.persistence import atomic_write_json
from .state import GenerationRecord, StageName


def _sign(timestamp: str, secret: str) -> str:
    if not secret:
        return ""
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def redact_webhook_text(text: str, config: FeishuConfig) -> str:
    """Scrub full webhook URL, path segment, token, and signing secret from logs."""
    result = text
    url = config.webhook
    if url:
        result = result.replace(url, "[redacted-webhook]")
        parsed = urlparse(url)
        if parsed.path:
            result = result.replace(parsed.path, "/[redacted-webhook-path]")
            tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
            if len(tail) >= 8:
                result = result.replace(tail, "[redacted-token]")
    if config.secret:
        result = result.replace(config.secret, "[redacted-secret]")
    return result


def _local_timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def send_feishu_card(
    config: FeishuConfig,
    *,
    title: str,
    lines: list[str],
    color: str = "blue",
    pool: urllib3.PoolManager | None = None,
) -> tuple[bool, str]:
    """Send one Feishu interactive card and return (ok, redacted_detail)."""
    ts = str(int(time.time()))
    body_lines = [*lines, f"Event time: {_local_timestamp()}"]
    payload: dict[str, Any] = {
        "msg_type": "interactive",
        "card": {
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": color,
            },
            "elements": [
                {
                    "tag": "div",
                    "text": {"tag": "lark_md", "content": "\n".join(body_lines)},
                }
            ],
        },
    }
    if config.secret:
        payload["timestamp"] = ts
        payload["sign"] = _sign(ts, config.secret)

    owns_pool = pool is None
    client = pool or urllib3.PoolManager()
    try:
        resp = client.request(
            "POST",
            config.webhook,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=urllib3.Timeout(
                connect=config.timeout_seconds, read=config.timeout_seconds
            ),
            retries=False,
            redirect=False,
        )
        if resp.status != 200:
            return False, redact_webhook_text(f"HTTP {resp.status}", config)
        try:
            result = json.loads(resp.data)
        except (UnicodeError, json.JSONDecodeError):
            return False, "HTTP 200: invalid Feishu receipt"
        if not isinstance(result, dict):
            return False, "HTTP 200: invalid Feishu receipt"
        code = result.get("code", result.get("StatusCode"))
        if code == 0:
            return True, "ok"
        message = result.get("msg") or result.get("StatusMessage") or "unknown error"
        return False, redact_webhook_text(f"Feishu code {code}: {message}", config)
    except Exception as error:
        return False, redact_webhook_text(f"{type(error).__name__}: {error}", config)
    finally:
        if owns_pool:
            client.clear()


class WorkflowNotifier:
    """Non-blocking background Feishu notifier with fast shutdown and dirty-only persistence."""

    def __init__(self, config: FeishuConfig | None, state_file: Path) -> None:
        self.config = config
        self.state_file = state_file
        self._queue: queue.Queue[tuple[str, list[str], str] | None] = queue.Queue()
        self._pool: urllib3.PoolManager | None = urllib3.PoolManager() if config else None
        self._thread: threading.Thread | None = None
        self._history: list[dict[str, Any]] = []
        if state_file.is_file():
            try:
                loaded = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("events"), list):
                    self._history = list(loaded["events"])[-50:]
            except (OSError, json.JSONDecodeError):
                pass
        if config is not None:
            self._thread = threading.Thread(
                target=self._run,
                name="neptrain-notifier",
                daemon=True,
            )
            self._thread.start()

    def notify(self, title: str, lines: list[str], *, color: str = "blue") -> None:
        if self.config is None:
            return
        self._queue.put((title, lines, color))

    def notify_generation(
        self, workflow_id: str, budget: int, record: GenerationRecord
    ) -> None:
        if self.config is None:
            return
        explore = record.stages[StageName.EXPLORE.value].metrics
        select = record.stages[StageName.SELECT.value].metrics
        label = record.stages[StageName.LABEL.value].metrics
        data = record.stages[StageName.DATASET.value].metrics
        lines = [
            f"DFT: {select.get('selected_count', 'unknown')} selected, "
            f"{label.get('labeled_count', 'unknown')} labeled",
            f"Training set: {data['dataset_count']} frames (+{data['added_count']})",
            f"Accuracy streak: {data['streak']}/{data['required_streak']}",
            f"Production coverage ready: {'yes' if data['production_ready'] else 'no'}",
        ]
        rmse = data["metrics"]
        metric_lines = [
            f"{symbol} {rmse[key]:.5g} {unit}"
            for key, symbol, unit in (
                ("energy_rmse", "E", "eV/atom"),
                ("force_rmse", "F", "eV/Å"),
                ("virial_rmse", "V", "eV/atom"),
                ("mforce_rmse", "M", "eV/μB"),
            )
            if rmse.get(key) is not None
        ]
        if metric_lines:
            lines.append("New-label RMSE before training: " + ", ".join(metric_lines))
        failed_batches = label.get("failed_batches", 0)
        partial = explore.get("all_md_completed") is False or bool(failed_batches)
        if partial:
            lines.insert(
                0, f"MD complete: {explore.get('completed_attempts', 'unknown')}/"
                f"{explore.get('attempt_count', 'unknown')} · DFT batches failed: {failed_batches}",
            )
        status = "partial results" if partial else "complete"
        self.notify(
            f"NepTrain · {workflow_id} · g{record.generation:03d}/{budget} {status}",
            lines,
            color="orange" if partial else "blue",
        )

    def _run(self) -> None:
        assert self.config is not None
        while True:
            item = self._queue.get()
            if item is None:
                return
            title, lines, color = item
            ok, detail = send_feishu_card(
                self.config, title=title, lines=lines, color=color, pool=self._pool
            )
            self._history.append(
                {
                    "time": _local_timestamp(),
                    "title": title,
                    "ok": ok,
                    "detail": detail,
                }
            )
            self._history = self._history[-50:]
            try:
                atomic_write_json(self.state_file, {"events": self._history})
            except OSError:
                pass

    def close(self, *, timeout: float = 2.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=timeout)
        if self._pool is not None:
            self._pool.clear()
            self._pool = None
