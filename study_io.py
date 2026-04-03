import csv
import json
import os
from threading import Lock, RLock
from typing import Any, Dict, List


_PATH_LOCKS: Dict[str, RLock] = {}
_PATH_LOCKS_GUARD = Lock()


def get_path_lock(path: str) -> RLock:
    abs_path = os.path.abspath(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(abs_path)
        if lock is None:
            lock = RLock()
            _PATH_LOCKS[abs_path] = lock
        return lock


def _ensure_parent_dir(path: str) -> str:
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return abs_path


def append_csv_row_locked(path: str, row: dict):
    abs_path = _ensure_parent_dir(path)
    lock = get_path_lock(abs_path)

    with lock:
        if (not os.path.exists(abs_path)) or os.path.getsize(abs_path) == 0:
            with open(abs_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=list(row.keys()),
                    restval="",
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerow(row)
            return

        with open(abs_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)
            existing_headers = [h for h in (reader.fieldnames or []) if h]

        headers: List[str] = list(existing_headers)
        for key in row.keys():
            if key not in headers:
                headers.append(key)

        with open(abs_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=headers,
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()
            if existing_rows:
                writer.writerows(existing_rows)
            writer.writerow(row)


def write_single_row_csv_locked(path: str, row: dict):
    abs_path = _ensure_parent_dir(path)
    lock = get_path_lock(abs_path)

    with lock:
        with open(abs_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(row.keys()),
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerow(row)


def write_json_locked(path: str, payload: dict | list):
    abs_path = _ensure_parent_dir(path)
    lock = get_path_lock(abs_path)

    with lock:
        with open(abs_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


def append_jsonl_locked(path: str, payload: dict):
    abs_path = _ensure_parent_dir(path)
    lock = get_path_lock(abs_path)

    with lock:
        with open(abs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False))
            f.write("\n")
