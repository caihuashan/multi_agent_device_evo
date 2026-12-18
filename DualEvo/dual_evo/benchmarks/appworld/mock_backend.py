"""Realistic stateful Mock AppWorld backend for local smoke tests & CI without `appworld` installed."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MockEvalTracker:
    success: bool
    pass_percentage: float
    pass_count: int
    total_count: int


class _MockApiDocs:
    def show_app_descriptions(self) -> str:
        apps = [
            {"name": "supervisor", "description": "Manage user profile, account passwords, and complete_task submission."},
            {"name": "venmo", "description": "Send/request money and inspect paginated payment transactions."},
            {"name": "spotify", "description": "Browse playlists, liked songs, and play/like tracks."},
            {"name": "todoist", "description": "Read and complete tasks across projects with due-date filters."},
        ]
        padding = [f"# registry_audit_entry_{i:03d}: schema_version=0.1.3.post1 verified=true" for i in range(95)]
        return json.dumps(apps, indent=2) + "\n" + "\n".join(padding)

    def show_api_descriptions(self, app_name: str) -> str:
        catalog: dict[str, list[dict[str, str]]] = {
            "supervisor": [
                {"name": "show_profile", "description": "Return supervisor's name, email, and phone."},
                {"name": "show_account_passwords", "description": "Return dict of app_name -> password."},
                {"name": "complete_task", "description": "Mark task complete: complete_task(answer=..., status='success')."},
            ],
            "venmo": [
                {"name": "login", "description": "login(email: str, password: str) -> {'access_token': str}"},
                {"name": "get_transactions", "description": "get_transactions(access_token: str, page_index: int = 0) -> list[dict]"},
                {"name": "send_money", "description": "send_money(access_token: str, receiver_email: str, amount: float, note: str)"},
            ],
            "spotify": [
                {"name": "login", "description": "login(email: str, password: str) -> {'access_token': str}"},
                {"name": "get_liked_songs", "description": "get_liked_songs(access_token: str, page_index: int = 0) -> list[dict]"},
                {"name": "create_playlist", "description": "create_playlist(access_token: str, title: str, song_ids: list[int]) -> dict"},
            ],
            "todoist": [
                {"name": "login", "description": "login(email: str, password: str) -> {'access_token': str}"},
                {"name": "list_tasks", "description": "list_tasks(access_token: str, include_completed: bool = False) -> list[dict]"},
                {"name": "close_task", "description": "close_task(access_token: str, item_id: int) -> dict"},
            ],
        }
        if app_name not in catalog:
            raise ValueError(f"Unknown app_name {app_name!r}. Call show_app_descriptions() first.")
        return json.dumps(catalog[app_name], indent=2)

    def show_api_doc(self, app_name: str, api_name: str) -> str:
        docs: dict[tuple[str, str], dict[str, Any]] = {
            ("venmo", "get_transactions"): {
                "parameters": {"access_token": "str (required)", "page_index": "int (0-indexed; iterate until empty list!)"},
                "returns": "list of {'id': int, 'direction': 'sent'|'received', 'peer_email': str, 'amount': float, 'note': str}",
            },
            ("venmo", "send_money"): {
                "parameters": {"access_token": "str", "receiver_email": "str", "amount": "float", "note": "str"},
            },
            ("spotify", "get_liked_songs"): {
                "parameters": {"access_token": "str", "page_index": "int (0-indexed; iterate until empty list!)"},
                "returns": "list of {'song_id': int, 'title': str, 'genre': str, 'duration_sec': int}",
            },
            ("spotify", "create_playlist"): {
                "parameters": {"access_token": "str", "title": "str", "song_ids": "list[int]"},
            },
            ("todoist", "list_tasks"): {
                "parameters": {"access_token": "str", "include_completed": "bool (default False)"},
                "returns": "list of {'item_id': int, 'title': str, 'priority': str, 'completed': bool}",
            },
            ("todoist", "close_task"): {
                "parameters": {"access_token": "str", "item_id": "int"},
            },
            ("supervisor", "complete_task"): {
                "parameters": {"answer": "str | int | float | None", "status": "'success' | 'fail'"},
            },
        }
        return json.dumps(docs.get((app_name, api_name), {"app": app_name, "api": api_name}), indent=2)


class MockAppWorldInstance:
    """In-memory multi-app stateful world matching `appworld.AppWorld` interface."""

    def __init__(self, task_id: str, experiment_name: str = "default", output_root: Path | None = None) -> None:
        self.task_id = task_id
        self.experiment_name = experiment_name
        self.output_root = output_root
        self._completed = False
        self._submitted_answer: Any = None
        self._submitted_status: str | None = None

        bucket = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16) % 3
        self._bucket = bucket
        self._email = "alex.rivera@example.com"
        self._passwords = {"venmo": "v_pass_91", "spotify": "s_pass_42", "todoist": "t_pass_77"}
        self._tokens = {k: f"tok_{k}_{task_id}" for k in self._passwords}

        self._sent_payments: list[dict[str, Any]] = []
        self._playlists: list[dict[str, Any]] = []
        self._closed_items: set[int] = set()

        if bucket == 0:
            self.instruction = (
                "Calculate the total amount I received from 'sam.lee@example.com' across ALL my Venmo transactions "
                "with 'dinner' in the note, and complete the task with that exact numeric total (e.g. '47.5')."
            )
            self._expected_answer = "47.5"
        elif bucket == 1:
            self.instruction = (
                "Create a new Spotify playlist titled 'Focus Jazz' containing all of my liked songs whose genre is "
                "'jazz' (check all pages of liked songs), then complete the task with the number of songs added."
            )
            self._expected_answer = "3"
        else:
            self.instruction = (
                "Close all open Todoist tasks with priority 'P1', and complete the task with the number of tasks you closed."
            )
            self._expected_answer = "2"

        self.task = type("MockTask", (), {"id": task_id, "instruction": self.instruction})()
        self._namespace: dict[str, Any] = {"apis": self._build_apis()}

    def _check_token(self, app: str, access_token: str) -> None:
        if access_token != self._tokens[app]:
            raise PermissionError(f"Invalid access_token for {app}. Login via apis.{app}.login(email, password) first.")

    def _build_apis(self) -> Any:
        outer = self

        class SupervisorApi:
            def show_profile(self) -> dict[str, str]:
                return {"name": "Alex Rivera", "email": outer._email}

            def show_account_passwords(self) -> dict[str, str]:
                return dict(outer._passwords)

            def complete_task(self, answer: Any = None, status: str = "success") -> dict[str, Any]:
                outer._completed = True
                outer._submitted_answer = "" if answer is None else str(answer).strip()
                outer._submitted_status = status
                return {"completed": True, "answer": outer._submitted_answer, "status": status}

        class VenmoApi:
            def login(self, email: str, password: str) -> dict[str, str]:
                if email != outer._email or password != outer._passwords["venmo"]:
                    raise PermissionError("Bad credentials")
                return {"access_token": outer._tokens["venmo"]}

            def get_transactions(self, access_token: str, page_index: int = 0) -> list[dict[str, Any]]:
                outer._check_token("venmo", access_token)
                pages = {
                    0: [
                        {"id": 1, "direction": "received", "peer_email": "sam.lee@example.com", "amount": 25.0, "note": "friday dinner"},
                        {"id": 2, "direction": "sent", "peer_email": "sam.lee@example.com", "amount": 10.0, "note": "dinner tip"},
                        {"id": 3, "direction": "received", "peer_email": "pat@example.com", "amount": 18.0, "note": "dinner"},
                    ],
                    1: [
                        {"id": 4, "direction": "received", "peer_email": "sam.lee@example.com", "amount": 22.5, "note": "thai dinner split"},
                    ],
                }
                return pages.get(page_index, [])

            def send_money(self, access_token: str, receiver_email: str, amount: float, note: str) -> dict[str, Any]:
                outer._check_token("venmo", access_token)
                rec = {"receiver_email": receiver_email, "amount": float(amount), "note": note}
                outer._sent_payments.append(rec)
                return {"status": "sent", **rec}

        class SpotifyApi:
            def login(self, email: str, password: str) -> dict[str, str]:
                if email != outer._email or password != outer._passwords["spotify"]:
                    raise PermissionError("Bad credentials")
                return {"access_token": outer._tokens["spotify"]}

            def get_liked_songs(self, access_token: str, page_index: int = 0) -> list[dict[str, Any]]:
                outer._check_token("spotify", access_token)
                pages = {
                    0: [
                        {"song_id": 101, "title": "Blue in Green", "genre": "jazz", "duration_sec": 327},
                        {"song_id": 102, "title": "Solar", "genre": "jazz", "duration_sec": 280},
                        {"song_id": 103, "title": "Neon Drive", "genre": "synthwave", "duration_sec": 210},
                    ],
                    1: [
                        {"song_id": 104, "title": "Autumn Leaves", "genre": "jazz", "duration_sec": 305},
                    ],
                }
                return pages.get(page_index, [])

            def create_playlist(self, access_token: str, title: str, song_ids: list[int]) -> dict[str, Any]:
                outer._check_token("spotify", access_token)
                pl = {"title": title, "song_ids": list(song_ids)}
                outer._playlists.append(pl)
                return {"playlist_id": len(outer._playlists), **pl}

        class TodoistApi:
            def login(self, email: str, password: str) -> dict[str, str]:
                if email != outer._email or password != outer._passwords["todoist"]:
                    raise PermissionError("Bad credentials")
                return {"access_token": outer._tokens["todoist"]}

            def list_tasks(self, access_token: str, include_completed: bool = False) -> list[dict[str, Any]]:
                outer._check_token("todoist", access_token)
                all_items = [
                    {"item_id": 11, "title": "Pay rent", "priority": "P1", "completed": 11 in outer._closed_items},
                    {"item_id": 12, "title": "Buy groceries", "priority": "P2", "completed": 12 in outer._closed_items},
                    {"item_id": 13, "title": "Submit tax form", "priority": "P1", "completed": 13 in outer._closed_items},
                    {"item_id": 14, "title": "Old P1 item", "priority": "P1", "completed": True},
                ]
                return all_items if include_completed else [x for x in all_items if not x["completed"]]

            def close_task(self, access_token: str, item_id: int) -> dict[str, Any]:
                outer._check_token("todoist", access_token)
                outer._closed_items.add(int(item_id))
                return {"closed": int(item_id)}

        return type(
            "ApisNamespace",
            (),
            {
                "api_docs": _MockApiDocs(),
                "supervisor": SupervisorApi(),
                "venmo": VenmoApi(),
                "spotify": SpotifyApi(),
                "todoist": TodoistApi(),
            },
        )()

    def execute(self, code: str) -> str:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<appworld_repl>", "exec"), self._namespace)
            out = buf.getvalue()
            return out if out.strip() else "Execution succeeded (no stdout)."
        except Exception:
            tb = traceback.format_exc(limit=4)
            return f"Execution failed.\n{tb}"

    def task_completed(self) -> bool:
        return self._completed

    def evaluate(self) -> MockEvalTracker:
        checks: list[bool] = [self._completed, self._submitted_status == "success"]
        if self._bucket == 0:
            checks.append(self._submitted_answer in {"47.5", "47.50"})
        elif self._bucket == 1:
            has_pl = any(
                p["title"] == "Focus Jazz" and sorted(p["song_ids"]) == [101, 102, 104]
                for p in self._playlists
            )
            checks.extend([has_pl, self._submitted_answer == "3"])
        else:
            checks.extend([self._closed_items == {11, 13}, self._submitted_answer == "2"])

        passed = sum(1 for c in checks if c)
        total = len(checks)
        success = passed == total
        pct = round(100.0 * passed / max(1, total), 2)

        if self.output_root is not None:
            eval_dir = self.output_root / "experiments" / "outputs" / self.experiment_name / "tasks" / self.task_id / "evaluation"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "result.json").write_text(
                json.dumps(
                    {
                        "task_id": self.task_id,
                        "success": success,
                        "pass_percentage": pct,
                        "pass_count": passed,
                        "total_count": total,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return MockEvalTracker(success=success, pass_percentage=pct, pass_count=passed, total_count=total)

    def close(self) -> None:
        return

    def __enter__(self) -> MockAppWorldInstance:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
