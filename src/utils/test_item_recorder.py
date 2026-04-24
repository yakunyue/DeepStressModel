from __future__ import annotations

import hashlib
import os
import queue
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from src.utils.logger import setup_logger

logger = setup_logger("test_item_recorder")


@dataclass
class TestItemRecord:
    created_at: float
    test_task_id: str
    session_name: str
    model_name: str
    dataset_name: str
    prompt_sha256: str
    prompt_preview: str
    success: int
    duration: float
    total_tokens: int
    total_chars: int
    error_msg: str


class TestItemRecorder:
    """
    逐条测试结果记录器（写入现有SQLite数据库）。
    - record() 仅入队，尽量不阻塞测试流程
    - 后台线程写SQLite，写入耗时不计入测试统计
    """

    def __init__(self, db_path: str, queue_maxsize: int = 20000):
        self.db_path = db_path
        self._q: "queue.Queue[TestItemRecord]" = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="TestItemRecorder", daemon=True)
        self._dropped = 0

        self._ensure_db_dir()
        self._thread.start()

    def _ensure_db_dir(self) -> None:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def record(
        self,
        *,
        test_task_id: str,
        session_name: str,
        model_name: str,
        dataset_name: str,
        prompt: str,
        success: bool,
        duration: float,
        total_tokens: int,
        total_chars: int,
        error_msg: str = "",
    ) -> None:
        prompt_preview = (prompt or "")[:200]
        prompt_sha = hashlib.sha256((prompt or "").encode("utf-8", errors="ignore")).hexdigest()

        item = TestItemRecord(
            created_at=time.time(),
            test_task_id=test_task_id,
            session_name=session_name,
            model_name=model_name,
            dataset_name=dataset_name,
            prompt_sha256=prompt_sha,
            prompt_preview=prompt_preview,
            success=1 if success else 0,
            duration=float(duration or 0.0),
            total_tokens=int(total_tokens or 0),
            total_chars=int(total_chars or 0),
            error_msg=error_msg or "",
        )

        try:
            self._q.put_nowait(item)
        except queue.Full:
            self._dropped += 1
            if self._dropped % 200 == 1:
                logger.warning(f"详细记录队列已满，已丢弃 {self._dropped} 条（避免影响压测）")

    def close(self, *, wait: bool = False, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if wait:
            self._thread.join(timeout=max(0.0, float(timeout_s)))

    def _run(self) -> None:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        try:
            # 提升并发写入容错
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except Exception:
                pass
            try:
                conn.execute("PRAGMA busy_timeout=3000;")
            except Exception:
                pass

            while not self._stop.is_set() or not self._q.empty():
                try:
                    item = self._q.get(timeout=0.2)
                except queue.Empty:
                    continue

                try:
                    conn.execute(
                        """
                        INSERT INTO test_item_records (
                            created_at, test_task_id, session_name, model_name, dataset_name,
                            prompt_sha256, prompt_preview,
                            success, duration, total_tokens, total_chars, error_msg
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item.created_at,
                            item.test_task_id,
                            item.session_name,
                            item.model_name,
                            item.dataset_name,
                            item.prompt_sha256,
                            item.prompt_preview,
                            item.success,
                            item.duration,
                            item.total_tokens,
                            item.total_chars,
                            item.error_msg,
                        ),
                    )
                    conn.commit()
                except Exception as e:
                    logger.warning(f"写入详细记录失败（忽略，不影响测试）：{e}")
                finally:
                    try:
                        self._q.task_done()
                    except Exception:
                        pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

