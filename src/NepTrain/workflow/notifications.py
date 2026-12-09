"""Hardened Feishu webhook notifications.

Fixes:
- Redacts full webhook URL, URL path (/open-apis/bot/v2/hook/<TOKEN>), and token
  so urllib3 connection/timeout errors never leak secrets to logs or status.
- Reuses a single urllib3.PoolManager closed cleanly on shutdown.
- Persists unsent cards before delivery and bounds the shutdown flush.
- Writes notifications.json only when state actually changes.
- Uses local system timezone with explicit UTC offset instead of hardcoded Asia/Shanghai.
"""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import queue
import stat
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlparse
from uuid import uuid4

import urllib3

from NepTrain.config.schema import FeishuConfig
from NepTrain.runtime.persistence import atomic_write_json, file_lock
from .state import GenerationRecord, StageName, WorkflowState


def _sampled_temperatures(attempts_file: str | None) -> str:
    if not attempts_file:
        return "unavailable"
    try:
        rows = json.loads(Path(attempts_file).read_text(encoding="utf-8"))["attempts"]
        temperatures = sorted({
            float(row["temperature"]) for row in rows
            if row.get("completed") or row.get("trajectory_file")
        })
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Cannot read MD sampling temperatures: %s", exc)
        return "unavailable"
    return ", ".join(f"{t:g}" for t in temperatures) + " K" if temperatures else "none recorded"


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


def _feishu_credentials_path() -> Path:
    return Path.home() / ".config" / "neptrain" / "feishu.json"


def _feishu_upload_credentials() -> dict[str, str]:
    path = _feishu_credentials_path()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return {
            "app_id": os.environ["NEPTRAIN_FEISHU_APP_ID"],
            "app_secret": os.environ["NEPTRAIN_FEISHU_APP_SECRET"],
        }
    with os.fdopen(fd, encoding="utf-8") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Feishu credentials must be a private owner-only file (0600)")
        data = json.load(handle)
    keys = ("app_id", "app_secret")
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip() for k in keys):
        raise ValueError("Feishu private configuration requires app_id and app_secret")
    return {k: data[k] for k in keys}


def _upload_parity_image(
    client: urllib3.PoolManager, timeout: float, path: str, sha256: str,
) -> str:
    with Path(path).open("rb") as handle:
        image = handle.read(10 * 1024 * 1024)
    if not image or len(image) >= 10 * 1024 * 1024:
        raise ValueError("image is empty or exceeds the Feishu upload limit")
    if hashlib.sha256(image).hexdigest() != sha256:
        raise ValueError("evaluation image changed after generation completion")

    def post(endpoint: str, **kwargs: Any) -> dict[str, Any]:
        response = client.request(
            "POST", "https://open.feishu.cn/open-apis/" + endpoint,
            timeout=timeout, retries=False, redirect=False, **kwargs,
        )
        if response.status != 200:
            raise ValueError(f"Feishu {endpoint}: HTTP {response.status}")
        data = json.loads(response.data)
        if not isinstance(data, dict) or data.get("code") != 0:
            raise ValueError(f"Feishu {endpoint} request rejected")
        return data

    auth = post("auth/v3/tenant_access_token/internal", json=_feishu_upload_credentials())
    token = auth.get("tenant_access_token")
    if not isinstance(token, str) or not token:
        raise ValueError("Feishu returned no tenant access token")
    result = post(
        "im/v1/images", headers={"Authorization": f"Bearer {token}"},
        fields={"image_type": "message", "image": ("evaluation-parity.png", image, "image/png")},
    )
    data = result.get("data")
    key = data.get("image_key") if isinstance(data, dict) else None
    if not isinstance(key, str) or not key:
        raise ValueError("Feishu returned no image key")
    return key


def send_feishu_card(
    config: FeishuConfig,
    *,
    title: str,
    lines: list[str],
    color: str = "blue",
    pool: urllib3.PoolManager | None = None,
    image_key: str | None = None,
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
    if image_key:
        payload["card"]["elements"].append({
            "tag": "img", "img_key": image_key,
            "alt": {"tag": "plain_text", "content": "New labels · reference versus prediction"},
        })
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
        self._pending = state_file.with_suffix(".pending")
        self._queue: queue.Queue[Path | None] = queue.Queue()
        self._pool: urllib3.PoolManager | None = None
        self._thread: threading.Thread | None = None

    def notify(
        self, title: str, lines: list[str], *, color: str = "blue",
        image: Mapping[str, str] | None = None,
    ) -> None:
        if self.config is None:
            return
        try:
            self._pending.mkdir(exist_ok=True, parents=True)
            event = self._pending / f"{time.time_ns()}-{uuid4().hex}.json"
            atomic_write_json(event, {
                "title": redact_webhook_text(title, self.config),
                "lines": [redact_webhook_text(line, self.config) for line in lines],
                "color": color,
                **({"image": image} if image else {}),
            })
            if self._thread is None:
                for pending in sorted(self._pending.glob("*.json")):
                    self._queue.put(pending)
                self._pool = urllib3.PoolManager()
                self._thread = threading.Thread(target=self._run, name="neptrain-notifier", daemon=True)
                self._thread.start()
            else:
                self._queue.put(event)
        except OSError as error:
            logging.getLogger(__name__).warning("Cannot queue Feishu notification: %s", error)

    def lifecycle(self, state: WorkflowState, event: str, detail: str = "", *, color: str = "blue") -> None:
        lines = [f"Generation: g{state.current_generation:03d} · Stage: {state.current_stage or 'between stages'}"]
        if detail:
            lines.append(detail)
        if state.active_run is not None:
            retained = sum(task.handle is not None and not task.collected for task in state.active_run.tasks)
            if retained:
                lines.append(f"Tracked job handles: {retained}; check workflow status --jobs.")
        lines.append(f"Workflow: {self.state_file.parent.parent}")
        self.notify(f"NepTrain · {state.workflow_id} {event}", lines, color=color)

    def monitoring(self, state: WorkflowState, error: str) -> None:
        if self.config is None:
            return
        marker = self.state_file.with_suffix(".monitor.json")
        try:
            if not marker.exists():
                if error:
                    atomic_write_json(marker, {"since": time.time(), "alerted": False})
                return
            outage = json.loads(marker.read_text(encoding="utf-8"))
            if not error:
                if outage["alerted"]:
                    self.lifecycle(state, "monitoring restored", color="green")
                marker.unlink()
            elif not outage["alerted"] and time.time() - outage["since"] >= 300:
                self.lifecycle(state, "monitoring unavailable", error, color="orange")
                atomic_write_json(marker, {**outage, "alerted": True})
        except (OSError, ValueError, KeyError) as exc:
            logging.getLogger(__name__).warning("Cannot record monitoring status: %s", exc)

    def notify_generation(
        self, workflow_id: str, budget: int, record: GenerationRecord
    ) -> None:
        if self.config is None:
            return
        explore_stage = record.stages[StageName.EXPLORE.value]
        explore = explore_stage.metrics
        select = record.stages[StageName.SELECT.value].metrics
        label = record.stages[StageName.LABEL.value].metrics
        data = record.stages[StageName.DATASET.value].metrics
        lines = [
            f"MD sampling temperatures (target): {_sampled_temperatures(explore_stage.artifacts.get('attempts'))}",
            f"DFT: {select.get('selected_count', 'unknown')} selected, "
            f"{label.get('labeled_count', 'unknown')} labeled",
            f"Training set: {data['dataset_count']} frames (+{data['added_count']})",
            f"Accuracy streak: {data['streak']}/{data['required_streak']}",
            f"Production coverage ready: {'yes' if data['production_ready'] else 'no'}",
        ]
        train = record.stages[StageName.TRAIN.value].metrics
        if train.get("candidate_activated") is False:
            lines.append("Candidate model rolled back; sampling used the previous active model.")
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
        image = None
        evaluate = record.stages.get(StageName.EVALUATE.value)
        if evaluate and (
            _feishu_credentials_path().is_file()
            or (os.getenv("NEPTRAIN_FEISHU_APP_ID") and os.getenv("NEPTRAIN_FEISHU_APP_SECRET"))
        ):
            chart = evaluate.artifacts.get("eval_parity_chart")
            digest = evaluate.artifact_hashes.get("eval_parity_chart")
            if chart and digest:
                image = {"path": chart, "sha256": digest}
        status = "partial results" if partial else "complete"
        self.notify(
            f"NepTrain · {workflow_id} · g{record.generation:03d}/{budget} {status}",
            lines,
            color="orange" if partial else "blue",
            image=image,
        )

    def _run(self) -> None:
        assert self.config is not None
        try:
            while True:
                try:
                    path = self._queue.get(timeout=60)
                except queue.Empty:
                    for pending in sorted(self._pending.glob("*.json")):
                        self._queue.put(pending)
                    continue
                if path is None:
                    break
                try:
                    with file_lock(self.state_file.with_suffix(".delivery.lock")):
                        if path.is_file():
                            self._deliver(path)
                except (OSError, ValueError, KeyError) as error:
                    logging.getLogger(__name__).warning("Cannot process Feishu notification: %s", error)
        finally:
            if self._pool is not None:
                self._pool.clear()

    def _deliver(self, path: Path) -> None:
        card = json.loads(path.read_text(encoding="utf-8"))
        history = []
        if self.state_file.is_file():
            try:
                events = json.loads(self.state_file.read_text(encoding="utf-8")).get("events")
                if isinstance(events, list):
                    history = [item for item in events if isinstance(item, dict)]
            except (ValueError, AttributeError):
                pass
        if any(item.get("id") == path.stem and item.get("ok") for item in history):
            path.unlink()
            return
        image = card.pop("image", None)
        image_warning = ""
        if image:
            assert self._pool is not None and self.config is not None
            try:
                card["image_key"] = _upload_parity_image(
                    self._pool, self.config.timeout_seconds, image["path"], image["sha256"],
                )
            except (OSError, ValueError, KeyError, urllib3.exceptions.HTTPError) as error:
                image_warning = f"Evaluation image unavailable: {error}"
                card["lines"].append(image_warning)
            else:
                atomic_write_json(path, card)
        for attempt in range(3):
            ok, detail = send_feishu_card(self.config, **card, pool=self._pool)
            if ok:
                break
            if card.get("image_key") and detail.startswith("Feishu code ") and "image" in detail.lower():
                # An explicit rejection means no card was delivered; retry the summary without the image.
                del card["image_key"]
                image_warning = "Evaluation image rejected by Feishu."
                card["lines"].append(image_warning)
                atomic_write_json(path, card)
            if attempt < 2:
                time.sleep(1)
        if ok and image_warning:
            detail = image_warning
        history.append({"id": path.stem, "time": _local_timestamp(), "title": card["title"], "ok": ok, "detail": detail})
        atomic_write_json(self.state_file, {"events": history[-50:]})
        if ok:
            path.unlink()

    def close(self, *, timeout: float = 15.0) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=timeout)
