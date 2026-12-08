from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from .contracts import utc_now_iso


class RunLogger:
    """Writes human-readable logs and structured JSONL events for CLI and API streaming."""

    def __init__(
        self,
        log_file: Path | None = None,
        jsonl_file: Path | None = None,
        listener: Callable[[dict[str, Any]], None] | None = None,
        name: str = "polycam_v2",
    ) -> None:
        self.log_file = log_file
        self.jsonl_file = jsonl_file
        self.listener = listener
        self._logger = logging.getLogger(f"{name}.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_file, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self._logger.addHandler(handler)

        if jsonl_file is not None:
            jsonl_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        message: str,
        level: str = "INFO",
        stage: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        event = {
            "timestamp": utc_now_iso(),
            "level": level,
            "stage": stage,
            "message": message,
            "data": data or {},
        }
        lvl = getattr(logging, level.upper(), logging.INFO)
        self._logger.log(lvl, f"[{stage or 'pipeline'}] {message}")
        if self.jsonl_file is not None:
            with open(self.jsonl_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        if self.listener is not None:
            self.listener(event)

    def close(self) -> None:
        for h in list(self._logger.handlers):
            h.close()
            self._logger.removeHandler(h)
