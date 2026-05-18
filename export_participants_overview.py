import csv
import json
from pathlib import Path


RESULTS_ROOT = Path("static/results_v2")
ADMIN_DIR = RESULTS_ROOT / "_study_admin"
OUTPUT_CSV = ADMIN_DIR / "participants_overview.csv"


def main():
    ADMIN_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for meta_path in sorted(RESULTS_ROOT.glob("*/study_meta.json")):
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            print(f"warning: could not read {meta_path}: {e}")
            continue

        if not isinstance(meta, dict):
            continue

        rows.append({
            "participant_id": meta.get("participant_id", ""),
            "sona_id": meta.get("sona_id", ""),
            "group_id": meta.get("group_id", ""),
            "started_via": meta.get("started_via", ""),
            "study_started_at": meta.get("study_started_at", ""),
            "study_finished_at": meta.get("study_finished_at", ""),
            "status": meta.get("status", ""),
            "pre_study_done": meta.get("pre_study_done", ""),
            "post_study_done": meta.get("post_study_done", ""),
            "current_setting_id": meta.get("current_setting_id", ""),
            "current_condition": meta.get("current_condition", ""),
            "completed_settings": json.dumps(meta.get("completed_settings", []), ensure_ascii=False),
            "last_event_at": meta.get("last_event_at", ""),
            "lock_active": meta.get("lock_active", ""),
            "participant_lock_token_present": meta.get("participant_lock_token_present", ""),
        })

    headers = [
        "participant_id",
        "sona_id",
        "group_id",
        "started_via",
        "study_started_at",
        "study_finished_at",
        "status",
        "pre_study_done",
        "post_study_done",
        "current_setting_id",
        "current_condition",
        "completed_settings",
        "last_event_at",
        "lock_active",
        "participant_lock_token_present",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
