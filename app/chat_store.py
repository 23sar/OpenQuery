"""Persistent multi-turn conversation history store."""

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Union


class ChatStore:
    """Thread-safe JSON-backed multi-turn conversation history store."""

    def __init__(self, storage_dir: Optional[Union[str, Path]] = None, max_messages: int = 40):
        self.storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.max_messages = max_messages
        self._lock = threading.Lock()
        self._sessions: Dict[str, List[Dict]] = {}
        if self.storage_dir is not None:
            self.load()

    @property
    def _history_path(self) -> Optional[Path]:
        return (self.storage_dir / "chat_history.json") if self.storage_dir else None

    def load(self) -> bool:
        """Load persisted chat sessions from disk if available."""
        if self._history_path is None or not self._history_path.exists():
            return False
        try:
            data = json.loads(self._history_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._sessions = {
                    str(k): list(v) for k, v in data.items() if isinstance(v, list)
                }
                return True
        except Exception as exc:
            print(f"Warning: could not load chat history ({exc}), starting fresh.")
        self._sessions = {}
        return False

    def _save(self):
        """Persist chat sessions atomically to disk."""
        if self.storage_dir is None or self._history_path is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        if not self._sessions:
            if self._history_path.exists():
                self._history_path.unlink()
            return
        tmp = self.storage_dir / "chat_history.json.tmp"
        tmp.write_text(json.dumps(self._sessions, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self._history_path))

    def get_messages(self, session_id: str = "default", limit: Optional[int] = None) -> List[Dict]:
        """Return stored messages for a session (most recent `limit` if specified)."""
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            msgs = list(self._sessions.get(sid, []))
        return msgs[-limit:] if limit else msgs

    def append_turn(
        self,
        question: str,
        answer: str,
        sources: Optional[List[Dict]] = None,
        session_id: str = "default",
    ):
        """Append a user/assistant exchange to the session and persist."""
        sid = (session_id or "default").strip() or "default"
        now = int(time.time())
        with self._lock:
            msgs = self._sessions.setdefault(sid, [])
            msgs.append({"role": "user", "content": question, "timestamp": now})
            msgs.append({
                "role": "assistant",
                "content": answer,
                "sources": sources or [],
                "timestamp": now,
            })
            if len(msgs) > self.max_messages:
                self._sessions[sid] = msgs[-self.max_messages:]
            self._save()

    def clear(self, session_id: Optional[str] = "default"):
        """Clear one session (or all sessions if session_id is None)."""
        with self._lock:
            if session_id is None:
                self._sessions = {}
            else:
                sid = (session_id or "default").strip() or "default"
                self._sessions.pop(sid, None)
            self._save()
