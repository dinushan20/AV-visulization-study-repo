from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import os
import time
import subprocess
import json
import csv
from uuid import uuid4
from functools import wraps
from datetime import datetime
from threading import Lock
import colorsys
import random
import hashlib
import re
import math
import numpy as np
from dataclasses import dataclass
from final_design_selector import select_final_design, FinalDesignSelectionError
from study_io import (
    append_csv_row_locked,
    append_jsonl_locked,
    get_path_lock,
    write_json_locked,
    write_single_row_csv_locked,
)



# --- Video coloring performance knobs ---
# If True and CUDA is available, mask-based overlays are blended on GPU (PyTorch),
# and (optionally) encoded with NVENC via ffmpeg for speed.
USE_CUDA_OVERLAY = True
CUDA_BATCH_SIZE = 32
USE_NVENC = True
# ---------------------------------------

MODELS = ["A", "B"]
MODEL_LABELS = {"A": "High", "B": "Competitor"}
TRIALS_PER_SESSION = 12

SETTINGS = {
    "S1": {"reliability": "R_high",       "mode": "static", "model": "A", "condition": "High_Static"},
    "S2": {"reliability": "R_competitor", "mode": "static", "model": "B", "condition": "Competitor_Static"},
    "S3": {"reliability": "R_high",       "mode": "mobo",   "model": "A", "condition": "High_MOBO"},
    "S4": {"reliability": "R_competitor", "mode": "mobo",   "model": "B", "condition": "Competitor_MOBO"},
}

STATIC_PRECOLORED_DIRECTORY = "static/static_precolored/"

RELIABILITY_VALUES = {
    # by reliability label
    "R_high": 0.864,
    "R_competitor": 0.842,
    # by model label (for /start/A debugging)
    "A": 0.864,
    "B": 0.842,
}

RELIABILITY_LABELS = {
    "R_high": "High",
    "R_competitor": "Competitor",
    "A": "High",
    "B": "Competitor",
}


STATIC_VISIBLE_CATEGORIES = ["vehicles", "people", "traffic_signs"]

# Flattened as [r,g,b,a, r,g,b,a, r,g,b,a] matching STATIC_VISIBLE_CATEGORIES order
STATIC_OVERLAY_COLORS = [
    60,  20, 220, 140.5,   # vehicles
    142,  0,   0, 140.5,   # people
    230, 230,  0, 140.5,   # traffic_signs
]


# 2x2 Latin-square order (4 groups).
LATIN4 = {
    1: ["S1", "S2", "S4", "S3"],
    2: ["S2", "S3", "S1", "S4"],
    3: ["S3", "S4", "S2", "S1"],
    4: ["S4", "S1", "S3", "S2"],
}

BASE_TRIALS_PER_SETTING = 20  # testing now; set to 20 later
EXTRA_FINAL_TRIALS = 1

STATIC_TRIALS_PER_SETTING = BASE_TRIALS_PER_SETTING + EXTRA_FINAL_TRIALS
MOBO_BASE_TRIALS_PER_SETTING = BASE_TRIALS_PER_SETTING

OPTIMIZER_PARAMETER_NAMES = [
    "alpha_vehicles",
    "alpha_people",
    "alpha_traffic_signs",
    "t_vehicles",
    "t_people",
    "t_traffic_signs",
]

OPTIMIZER_OBJECTIVE_NAMES = [
    "obj_trust_calibration_error",
    "obj_mental_demand",
    "obj_aesthetics",
]

LEGACY_OPTIMIZER_PARAMETER_NAMES = [f"param_{i+1}" for i in range(6)]
LEGACY_OPTIMIZER_OBJECTIVE_NAMES = [f"obj_{i+1}" for i in range(3)]

OPTIMIZER_PARAMETER_ALIASES = {
    official: [legacy]
    for official, legacy in zip(OPTIMIZER_PARAMETER_NAMES, LEGACY_OPTIMIZER_PARAMETER_NAMES)
}

OPTIMIZER_OBJECTIVE_ALIASES = {
    official: [legacy]
    for official, legacy in zip(OPTIMIZER_OBJECTIVE_NAMES, LEGACY_OPTIMIZER_OBJECTIVE_NAMES)
}





def _base36(n: int) -> str:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    if n == 0:
        return "0"
    s = []
    while n:
        n, r = divmod(n, 36)
        s.append(alphabet[r])
    return "".join(reversed(s))

def make_pid():
    """
    Human-readable participant id.
    Example: user-k3x9p1-0427  (short, reusable, low collision risk)
    """
    ts_part = _base36(int(time.time()))[-6:]     # 6 chars from timestamp
    rand_part = f"{random.randint(0, 9999):04d}" # 4 digits
    return f"user-{ts_part}-{rand_part}"


def normalize_sona_id(raw_value) -> str:
    """
    Normalize the SONA ID received from GitHub/SONA.

    Expected examples:
    - "2345"
    - "TEST123"
    - "NULL"

    We keep only safe characters so it can be logged safely.
    """
    value = str(raw_value or "").strip()

    if not value:
        return "NULL"

    # Prevent weird URL/path fragments from entering logs.
    value = value.split("?")[0].split("#")[0].strip()

    # Keep only safe ID characters.
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    value = value[:128]

    return value or "NULL"


def get_current_sona_id() -> str:
    return normalize_sona_id(session.get("sona_id", "NULL"))


def capture_sona_id_from_request() -> str:
    """
    Capture sona_id from ?sona_id=... when available.
    If missing, preserve the current session value or use NULL.
    """
    raw_sona_id = request.args.get("sona_id")

    if raw_sona_id is not None:
        session["sona_id"] = normalize_sona_id(raw_sona_id)
    else:
        session.setdefault("sona_id", "NULL")

    return get_current_sona_id()

# import all needed functions for video processing and coloring
from video_coloring import get_category_colors, color_video, load_segmentation_frames_fast

# import the optimizer class from the optimizer.py file
from optimizer import MOBO_Optimizer

def _read_selection_file(path: str):
    """Return (skipable: bool, entries: list[(filename, state_or_pos)]).
    Skips blanks/BOM and malformed lines safely."""
    skipable = True
    entries = []
    if not os.path.exists(path):
        return skipable, entries
    with open(path, "r", encoding="utf-8-sig") as f:
        head = f.readline()
        if head:
            skipable = head.strip().lower().startswith("skipable")
        for line in f:
            s = line.strip()
            if not s or ":" not in s:
                continue
            left, right = s.split(":", 1)
            left, right = left.strip(), right.strip()
            if not left or not right:
                continue
            entries.append((left, right))
    return skipable, entries


def _condition_label_from_parts(
    *,
    setting_id: str | None = None,
    reliability: str | None = None,
    mode: str | None = None,
) -> str:
    if setting_id in SETTINGS:
        return SETTINGS[setting_id]["condition"]

    rel_label = RELIABILITY_LABELS.get(str(reliability), str(reliability or "NA"))
    mode_label = "MOBO" if mode == "mobo" else "Static"
    return f"{rel_label}_{mode_label}"


##########  !!! Important !!!  ##########
# This code needs two environments to run.
# The first (the optimizer environment) has everything installed needed to run the webserver, the video overlay and the multiobjective optimizer
# The second (the segmentation environment) is only used once a video is uploaded in the admin panel and needs to be segmented
# The main.py runs in the first environment and starts a new process with the other environment once a video segmentation starts
# You can find the yaml file for both environments in the Optimizer and Segmentation folder
# This is the name of the conda environment that contains the segmentation
SEGMENTATION_ENV = "segmentation_env" # old: softwareprojekt_tim_fabi_segmentation

# Create Flask App
app = Flask(__name__, static_folder = 'static')
app.secret_key = b'_5#y2L"F4Q8z\n\xec]/'

ACTIVE_PARTICIPANT_TIMEOUT_SECONDS = 3 * 60 * 60
active_participants = {}
_active_participants_guard = Lock()
RATING_SUBMISSION_TIMEOUT_SECONDS = ACTIVE_PARTICIPANT_TIMEOUT_SECONDS
processed_rating_submissions = {}
_rating_submissions_guard = Lock()


def _current_timestamp() -> float:
    return time.time()


def _timestamp_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _cleanup_stale_participant_locks(now: float | None = None):
    now = _current_timestamp() if now is None else now
    stale_pids = []
    for pid, info in active_participants.items():
        last_seen = float(info.get("last_seen", info.get("started_at", 0.0)))
        if now - last_seen > ACTIVE_PARTICIPANT_TIMEOUT_SECONDS:
            stale_pids.append(pid)

    for pid in stale_pids:
        active_participants.pop(pid, None)


def _participant_is_active(pid) -> bool:
    pid = str(pid)
    now = _current_timestamp()
    with _active_participants_guard:
        _cleanup_stale_participant_locks(now)
        return pid in active_participants


def _lock_participant(pid, lock_token: str | None = None):
    pid = str(pid)
    now = _current_timestamp()
    token = lock_token or uuid4().hex
    with _active_participants_guard:
        _cleanup_stale_participant_locks(now)
        existing = active_participants.get(pid) or {}
        active_participants[pid] = {
            "started_at": float(existing.get("started_at", now)),
            "last_seen": now,
            "lock_token": token,
        }
    return token


def _try_lock_participant(pid, lock_token: str | None = None):
    pid = str(pid)
    now = _current_timestamp()
    token = lock_token or uuid4().hex
    with _active_participants_guard:
        _cleanup_stale_participant_locks(now)
        if pid in active_participants:
            return None
        active_participants[pid] = {
            "started_at": now,
            "last_seen": now,
            "lock_token": token,
        }
    return token


def _touch_participant(pid, lock_token: str | None = None) -> bool:
    pid = str(pid)
    now = _current_timestamp()
    with _active_participants_guard:
        _cleanup_stale_participant_locks(now)
        existing = active_participants.get(pid)
        if existing is None:
            return False
        if lock_token is not None and existing.get("lock_token") != lock_token:
            return False
        existing["last_seen"] = now
        return True


def _unlock_participant(pid, lock_token: str | None = None) -> bool:
    pid = str(pid)
    with _active_participants_guard:
        existing = active_participants.get(pid)
        if existing is None:
            return False
        if lock_token is not None and existing.get("lock_token") != lock_token:
            return False
        active_participants.pop(pid, None)
        return True


def _touch_current_participant() -> bool:
    pid = session.get("participant_id")
    lock_token = session.get("participant_lock_token")
    if pid is None or not lock_token:
        return False
    return _touch_participant(pid, lock_token)


def _unlock_current_participant() -> bool:
    pid = session.get("participant_id")
    lock_token = session.get("participant_lock_token")
    if pid is None or not lock_token:
        return False
    return _unlock_participant(pid, lock_token)


def _cleanup_processed_rating_submissions(now: float | None = None):
    now = _current_timestamp() if now is None else now
    stale_keys = [
        key
        for key, timestamp in processed_rating_submissions.items()
        if now - float(timestamp) > RATING_SUBMISSION_TIMEOUT_SECONDS
    ]
    for key in stale_keys:
        processed_rating_submissions.pop(key, None)


def _reserve_rating_submission(rating_token: str | None) -> bool:
    token = str(rating_token or "").strip()
    if not token:
        return False

    key = "|".join(
        [
            str(session.get("participant_id", "NA")),
            str(session.get("setting_id", "NA")),
            str(session.get("process_user_id", "NA")),
            token,
        ]
    )
    now = _current_timestamp()
    with _rating_submissions_guard:
        _cleanup_processed_rating_submissions(now)
        if key in processed_rating_submissions:
            return False
        processed_rating_submissions[key] = now
        return True


def _participant_already_active_response(pid, *, wants_json: bool = False):
    pid = str(pid)
    if wants_json:
        return jsonify({
            "status": "error",
            "message": f"participant id {pid} is already active",
            "participant_id": pid,
        }), 409

    return render_template("participant_already_active.html", participant_id=pid), 409

# File pths
VIDEO_DIRECTORY = "static/videos/"
ORIG_VIDEOS_DIRECTORY = "static/orig_videos/"
VIDEO_PROCESSING_DIRECTORY = "static/videos_in_processing/"
VIDEO_SELECTION_FILE = "static/orig_videos_selection.txt"
RESULTS_FILE = "static/results/results.csv"
ENABLE_LEGACY_RESULTS_CSV = False

# v2 per-participant results (keeps existing RESULTS_FILE untouched)
RESULTS_V2_ROOT = "static/results_v2"
RESULTS_V2_USERS_DIR = RESULTS_V2_ROOT

SEGMENTATION_DIRECTORY = "static/video_segmentation/"

optimizers = {} # Hier wird für jeden User eine Optimizer gespeichert. Aufbau ist process_user_id: MOBO_Optimizer
users = {'a': 'a'} # Anmeldeoptionen für das Admin Panel

@app.get("/start/<model>")
def start_model(model):
    assert model in MODELS
    create_session(model)
    _ensure_study_state(reset_index=True)
    _init_optimizer_and_first_video()          # <-- add this
    return redirect(url_for("loading_current_setting"))


@app.get("/start_participant/<int:pid>")
def start_participant(pid: int):
    """
    Start a study session for a given participant ID.

    We map the participant to one of the 4 Latin-square rows,
    and store the resulting order of settings S1..S4 in the session.
    """

    pid_str = str(pid)
    lock_token = _try_lock_participant(pid_str)
    if lock_token is None:
        group = ((pid - 1) % 4) + 1
        log_participant_event(
            "duplicate_participant_blocked",
            participant_id=pid_str,
            group_id=str(group),
            settings_order=LATIN4[group],
            started_via="start_participant",
            blocked_route="/start_participant/<int:pid>",
        )
        return _participant_already_active_response(pid_str)

    try:
        _unlock_current_participant()

        # Important: avoid leaking state from a previous participant in the same browser
        sona_id = capture_sona_id_from_request()
        session.clear()
        session["sona_id"] = sona_id

        # Keep participant id as string for logging
        session["participant_id"] = pid_str
        session["participant_lock_token"] = lock_token

        # Map pid -> group 1..4
        group = ((pid - 1) % 4) + 1
        settings_order = LATIN4[group]   # e.g. ["S1","S2","S4","S3"]
        session["group_id"] = str(group)

        session["settings_order"] = settings_order
        session["settings_idx"] = 0      # index into settings_order
        _lock_participant(pid_str, lock_token)
        init_participant_meta(started_via="start_participant")
        log_participant_event("study_started", started_via="start_participant")

        # Jump into the first setting
        return redirect(url_for("pre_study"))
    except Exception:
        _unlock_participant(pid_str, lock_token)
        raise


def get_model_order_for_participant(pid_int: int):
    """Return the S1..S4 order row for this participant."""
    group = ((pid_int - 1) % 4) + 1  # 1..4
    return LATIN4[group]




@app.get("/start_current_setting")
def start_current_setting():
    """
    Initialize the current setting (S1..S4) for this participant.

    Uses SETTINGS to map Sx -> reliability, mode (static/mobo), and model (A/B).
    """
    _touch_current_participant()

    if not session.get("pre_study_done", False):
        return redirect(url_for("pre_study"))

    if session.get("post_setting_required", False):
        return redirect(url_for("post_setting"))

    settings_order = session.get("settings_order")
    if not settings_order:
        return redirect(url_for("index"))

    idx = session.get("settings_idx", 0)
    if idx >= len(settings_order):
        return redirect(url_for("thank_you"))

    setting_id = settings_order[idx]
    cfg = SETTINGS[setting_id]

    session["setting_id"] = setting_id
    session["reliability"] = cfg["reliability"]
    session["mode"] = cfg["mode"]
    session["model"] = cfg["model"]
    session["condition_label"] = cfg["condition"]

    create_session(session["model"])
    _ensure_study_state(reset_index=True)

    # STATIC can initialize directly as before
    if session["mode"] == "static":
        _init_static_condition()
        update_participant_meta(
            current_setting_id=setting_id,
            current_condition=cfg["condition"],
            completed_settings=_completed_settings_snapshot(),
        )
        log_participant_event("setting_started")
        return redirect(url_for("loading_current_setting"))

    # MOBO: show loading page first, then bootstrap initial video
    session["needs_initial_mobo_bootstrap"] = True
    update_participant_meta(
        current_setting_id=setting_id,
        current_condition=cfg["condition"],
        completed_settings=_completed_settings_snapshot(),
    )
    log_participant_event("setting_started")
    return redirect(url_for("loading_current_setting"))


@app.get("/loading_current_setting")
def loading_current_setting():
    if "participant_id" not in session:
        return redirect(url_for("index"))

    _touch_current_participant()
    iteration_current, iteration_total = _current_video_iteration_progress()
    is_bootstrap = bool(
        session.get("mode") == "mobo"
        and session.get("needs_initial_mobo_bootstrap", False)
    )

    return render_template(
        "loading_current_setting.html",
        iteration_current=iteration_current,
        iteration_total=iteration_total,
        next_url=url_for("video_page"),
        is_bootstrap=is_bootstrap,
        loading_subtitle=(
            "Preparing first video..."
            if is_bootstrap
            else "Preparing next video..."
        ),
    )

@app.post("/bootstrap_current_setting")
def bootstrap_current_setting():
    if "participant_id" not in session:
        return jsonify({"status": "error", "message": "no active session"}), 400

    _touch_current_participant()

    if session.get("mode") != "mobo":
        return jsonify({"status": "ok", "next": url_for("video_page")})

    # guard against duplicate initialization on refresh
    if session.get("needs_initial_mobo_bootstrap", False):
        _init_mobo_condition()
        session["needs_initial_mobo_bootstrap"] = False

    return jsonify({"status": "ok", "next": url_for("video_page")})


def create_session(model):
    session.setdefault("participant_id", make_pid())
    session["user_id"] = str(session.get("participant_id", "NA"))
    session.setdefault("group_id", "-1")
    session["model"] = model
    session["trial_idx"] = 0
    session.setdefault("completed_models", [])

@app.get("/post_study")
def post_study():
    if "participant_id" not in session:
        return redirect(url_for("index"))

    _touch_current_participant()
    update_participant_meta(
        current_setting_id=None,
        current_condition=None,
        completed_settings=_completed_settings_snapshot(),
    )
    return render_template("post_study_and_demographics.html")

@app.post("/submit_post_study")
def submit_post_study():
    if "participant_id" not in session:
        return jsonify({"status": "error", "message": "no active session"}), 400

    _touch_current_participant()

    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()

    try:
        v2_save_post_study(payload or {})
        v2_save_post_study_demographics(payload or {})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

    update_participant_meta(
        post_study_done=True,
        current_setting_id=None,
        current_condition=None,
        completed_settings=_completed_settings_snapshot(),
    )
    log_participant_event("post_study_submitted")
    return jsonify({"status": "ok", "next": url_for("thank_you")})

@app.route('/')
def index():
    sona_id = capture_sona_id_from_request()

    _, rows = _read_selection_file(VIDEO_SELECTION_FILE)
    videos_available = len(rows) > 0

    # Pre-generate an ID once (so refresh doesn't constantly change it)
    session.setdefault("pre_participant_id", make_pid())

    return render_template(
        'start_page.html',
        videos_available=videos_available,
        participant_id=session["pre_participant_id"],
        sona_id=sona_id,
    )


@app.get("/start_participant_auto")
def start_participant_auto():
    """
    Starts the session with an auto-generated participant ID.
    No manual input.
    """
    pid = session.get("pre_participant_id") or make_pid()
    pid_str = str(pid)
    h = hashlib.sha256(pid_str.encode("utf-8")).hexdigest()
    group = (int(h, 16) % 4) + 1  # 1..4
    lock_token = _try_lock_participant(pid_str)
    if lock_token is None:
        log_participant_event(
            "duplicate_participant_blocked",
            participant_id=pid_str,
            group_id=str(group),
            settings_order=LATIN4[group],
            started_via="start_participant_auto",
            blocked_route="/start_participant_auto",
        )
        return _participant_already_active_response(pid_str)

    try:
        _unlock_current_participant()

        # avoid leaking state from a previous participant in the same browser
        sona_id = capture_sona_id_from_request()
        session.clear()
        session["sona_id"] = sona_id

        session["participant_id"] = pid_str
        session["participant_lock_token"] = lock_token

        # Deterministic group mapping from the string ID (stable across server restarts)
        session["settings_order"] = LATIN4[group]
        session["group_id"] = str(group)
        session["settings_idx"] = 0
        session["completed_settings"] = []
        session["completed_models"] = []
        _lock_participant(pid_str, lock_token)
        init_participant_meta(started_via="start_participant_auto")
        log_participant_event("study_started", started_via="start_participant_auto")

        return redirect(url_for("pre_study"))
    except Exception:
        _unlock_participant(pid_str, lock_token)
        raise



# @app.route('/')
# def index():
#     # Prüfen, ob eines der videos für die Studie ausgewählt ist
#     videos_available = False
#     with open(VIDEO_SELECTION_FILE, 'r') as file:
#         file.readline() #skipable / not skipable line
#         for line in file:
#             _, position_in_order = line.strip().split(':')
#             if position_in_order.isnumeric():
#                 videos_available = True


    # Startseite mit Willkommensbotschaft und Erklärung des Projektes
    #return render_template('start_page.html', videos_available=videos_available)

def get_video_path(video_id):
    base = os.path.join("static", "videos", session["model"])  # new
    return os.path.join(base, f"{video_id}.mp4")               # or your scheme


def _init_optimizer_and_first_video():
    # Load categories / bounds
    category_colors, _, visible_categories, _, bounds = get_category_colors()
    session['category_colors'] = {str(k): v for k, v in category_colors.items()}
    session['visible_categories'] = visible_categories
    session['bounds'] = bounds

    # Load model-aware optimizer settings
    opt_settings = {"seed" : 5, "num_initial_samples" : 5, "num_iterations" : 20, "batch_size" : 1, "num_restart" : 10, "raw_samples" : 2048, "mc_samples" : 512}
    opt_settings.update(load_optimizer_options(session.get("model")))
    # Create optimizer
    optimizer = MOBO_Optimizer(
    problem_dim=6,
    num_objs=3,
    num_initial_samples=opt_settings["num_initial_samples"],
    num_iterations=opt_settings["num_iterations"],
    seed=opt_settings["seed"],
    batch_size=opt_settings["batch_size"],
    num_restart=opt_settings["num_restart"],
    raw_samples=opt_settings["raw_samples"],
    mc_samples=opt_settings["mc_samples"],
    user_id=str(session.get("participant_id", "NA")),
    condition_id=str(session.get("setting_id", "NA")),
    group_id=str(session.get("group_id", "-1")),
    objective_smaller_is_better=[True, True, False],
    objective_bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    condition_label=str(session.get("condition_label", session.get("setting_id", "NA"))),
    results_root=RESULTS_V2_ROOT,
    participant_log_dir=_v2_participant_dir(),
    condition_log_dir=_v2_setting_dir(),
    )

    # store optimizer for this setting/session
    optimizers[session["process_user_id"]] = optimizer
    session["mobo_total_iterations"] = optimizer.num_iterations

    suggestion = optimizer.get_parameter_suggestion([])

    session["design_params"] = suggestion6_to_design_params(suggestion)

    session["overlay_colors"] = suggestion6_to_overlay_colors(
        suggestion,
        session["visible_categories"],
        session["bounds"]
    )


    # Render first video for this model
    color_video(
        session['videos'][session['current_video_index']],
        session["process_user_id"] + ".mp4",
        ORIG_VIDEOS_DIRECTORY,
        model_path(VIDEO_DIRECTORY),          # <— was VIDEO_DIRECTORY
        model_path(SEGMENTATION_DIRECTORY),   # <— was SEGMENTATION_DIRECTORY
        category_colors,
        session['visible_categories'],
        session['overlay_colors'],
        session['bounds'],
        segmentation_frames=load_segmentation_frames_fast(model_path(SEGMENTATION_DIRECTORY) + session['videos'][session['current_video_index']].replace('.mp4', '.json')),
        use_cuda=USE_CUDA_OVERLAY,
        batch_size=CUDA_BATCH_SIZE,
        use_nvenc=USE_NVENC,
    )

def _init_mobo_condition():
    """
    Initialization for a MOBO setting (adaptive condition).

    For now this simply wraps the existing optimizer+video initialization logic.
    """

    session["mobo_trial_idx"] = 0             # base trials rated so far
    session["mobo_replay_active"] = False     # True only for the extra (N+1) replay
    session["mobo_replay_of_iteration"] = ""  # which base iteration was selected
    session["mobo_best_compromise_score"] = ""
    session["mobo_replay_parameter_values"] = {}
    session["mobo_total_iterations"] = MOBO_BASE_TRIALS_PER_SETTING
    _init_optimizer_and_first_video()


# def _init_static_condition():
#     """
#     Initialization for a static setting (non-adaptive condition).
#     """
#     # Reset static trial counter for this setting
#     session['static_trial_idx'] = 0

#     # Load category info and bounds
#     category_colors, _, visible_categories, _, bounds = get_category_colors()
#     session["category_colors"] = {str(k): v for k, v in category_colors.items()}
#     session["visible_categories"] = visible_categories
#     session["bounds"] = bounds

#     # Build a fixed overlay using the 3-class color scheme:
#     # vehicles=blue, VRUs=red, traffic signs=yellow (Jansen et al., 2025; Colley et al., 2021; Cityscapes)
#     VEHICLE_CATS = {"vehicles", "vehicle", "car", "bus", "truck", "train"}
#     VRU_CATS     = {"people", "person", "rider", "bicycle", "motorcycle", "vru", "vrus"}
#     TRAFFIC_CATS = {"traffic sign", "traffic signs", "traffic_sign",
#                     "traffic light", "traffic lights", "traffic_light", "pole", "poles", "traffic_signs" }

#     VEHICLE_RGB = (60, 20, 220)     # blue
#     VRU_RGB     = (142, 0, 0)       # red
#     TRAFFIC_RGB = (230, 230, 0)     # yellow

#     def _clamp(v, low, high):
#         return max(low, min(high, v))

#     overlay_colors = []
#     for cat in visible_categories:
#         key = str(cat).strip().lower()

#         if key in VEHICLE_CATS:
#             r, g, b = VEHICLE_RGB
#         elif key in VRU_CATS:
#             r, g, b = VRU_RGB
#         elif key in TRAFFIC_CATS:
#             r, g, b = TRAFFIC_RGB
#         else:
#             # fallback: midpoint RGB (old behavior)
#             r = (bounds[cat]["r"][0] + bounds[cat]["r"][1]) / 2.0
#             g = (bounds[cat]["g"][0] + bounds[cat]["g"][1]) / 2.0
#             b = (bounds[cat]["b"][0] + bounds[cat]["b"][1]) / 2.0

#         # clamp RGB to bounds
#         r = _clamp(r, bounds[cat]["r"][0], bounds[cat]["r"][1])
#         g = _clamp(g, bounds[cat]["g"][0], bounds[cat]["g"][1])
#         b = _clamp(b, bounds[cat]["b"][0], bounds[cat]["b"][1])

#         # keep alpha consistent (midpoint), but ensure it won’t be cut off by a_cut
#         a_low, a_high = bounds[cat]["a"]
#         a_mid = (a_low + a_high) / 2.0
#         a_cut = bounds[cat].get("a_cut", a_low)
#         a = max(a_mid, a_cut + 1)
#         a = _clamp(a, a_low, a_high)

#         overlay_colors.extend([r, g, b, a])

#     session["overlay_colors"] = overlay_colors


#     # Render first video with this static overlay (no optimizer)
#     color_video(
#         session["videos"][session["current_video_index"]],
#         session["process_user_id"] + ".mp4",
#         ORIG_VIDEOS_DIRECTORY,
#         model_path(VIDEO_DIRECTORY),
#         model_path(SEGMENTATION_DIRECTORY),
#         category_colors,
#         visible_categories,
#         overlay_colors,
#         bounds,
#     )

def _init_static_condition():
    session["static_trial_idx"] = 0

    session["use_precolored_static"] = True
    session["static_precolored_file"] = f"{session['reliability']}.mp4"

    # These are ONLY for logging in results.csv
    session["visible_categories"] = STATIC_VISIBLE_CATEGORIES
    session["overlay_colors"] = STATIC_OVERLAY_COLORS

    # optional (keeps your code safe if something expects it)
    session["design_params"] = {}







@app.route('/create_video', methods=['POST'])
def create_video():
    data = request.get_json(silent=True) or {}
    pid_raw = data.get("userName") or data.get("participant_id")

    try:
        pid = int(pid_raw)
        if pid < 1:
            raise ValueError
    except Exception:
        return jsonify({"status": "error", "message": "participant id must be a positive integer"}), 400

    pid_str = str(pid)
    lock_token = _try_lock_participant(pid_str)
    if lock_token is None:
        group = ((pid - 1) % 4) + 1
        log_participant_event(
            "duplicate_participant_blocked",
            participant_id=pid_str,
            group_id=str(group),
            settings_order=LATIN4[group],
            started_via="create_video",
            blocked_route="/create_video",
        )
        return _participant_already_active_response(pid_str, wants_json=True)

    try:
        _unlock_current_participant()

        # Start clean (same idea as start_participant does)
        sona_id = normalize_sona_id(data.get("sona_id") or session.get("sona_id", "NULL"))
        session.clear()
        session["sona_id"] = sona_id

        # Same Latin-square logic you already use in start_participant()
        group = ((pid - 1) % 4) + 1
        session["participant_id"] = pid_str
        session["participant_lock_token"] = lock_token
        session["group_id"] = str(group)
        session["settings_order"] = LATIN4[group]
        session["settings_idx"] = 0
        session["completed_settings"] = []
        session["completed_models"] = []

        # Same setup you already do in start_current_setting()
        setting_id = session["settings_order"][session["settings_idx"]]
        setting = SETTINGS[setting_id]

        create_session(setting["model"])
        session["setting_id"] = setting_id
        session["current_setting"] = setting_id
        session["mode"] = setting["mode"]
        session["reliability"] = setting["reliability"]
        session["condition_label"] = setting["condition"]

        _ensure_study_state(reset_index=True)

        if session["mode"] == "mobo":
            _init_mobo_condition()
        else:
            _init_static_condition()

        _lock_participant(pid_str, lock_token)
        init_participant_meta(started_via="create_video")
        log_participant_event("study_started", started_via="create_video")
        log_participant_event("setting_started", started_via="create_video")
        update_participant_meta(
            current_setting_id=setting_id,
            current_condition=setting["condition"],
            completed_settings=_completed_settings_snapshot(),
        )
        return jsonify({"status": "ok"})
    except Exception:
        _unlock_participant(pid_str, lock_token)
        raise



def model_path(root: str) -> str:
    """Append current session model subfolder: e.g., 'static/videos/' -> 'static/videos/A/'."""
    m = session.get("model")
    return os.path.join(root, m, "") if m else root



def map_range(x, out):
  return x.item() * (out[1] - out[0]) + out[0]

def _as_float(x):
    return float(x.item()) if hasattr(x, "item") else float(x)

def hsl_hue_to_rgb255(hue_deg: float, s: float = 1.0, l: float = 0.5):
    # colorsys uses HLS order: (h, l, s)
    h = (hue_deg % 360.0) / 360.0
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1.0 / 2.4)) - 0.055


def hue_delta_deg(a: float, b: float) -> float:
    return ((b - a + 540.0) % 360.0) - 180.0


def hue_cos_window(h: float, center: float, halfwidth: float) -> float:
    d = abs(hue_delta_deg(center, h))
    if d >= halfwidth:
        return 0.0
    x = d / halfwidth
    return 0.5 * (1.0 + math.cos(math.pi * x))


def bump_mid(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)


def quadratic_interp(t: float, y0: float, y_mid: float, y1: float) -> float:
    return (2 * t * t - 3 * t + 1) * y0 + (-4 * t * t + 4 * t) * y_mid + (2 * t * t - t) * y1


def quadratic_hue(t: float, h0: float, hm: float, h1: float) -> float:
    d0m = hue_delta_deg(h0, hm)
    dm1 = hue_delta_deg(hm, h1)
    total_delta = d0m + dm1
    delta = quadratic_interp(t, 0.0, d0m, total_delta)
    return (h0 + delta) % 360.0


def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "people":
        return 1.22 if (330 <= h or h <= 35) else 1.10
    if cls == "vehicles":
        return 0.88
    if cls == "traffic_signs":
        return 0.76
    return 1.0


def get_lightness_bias(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "traffic_signs":
        return -0.03 * hue_cos_window(h, center=95.0, halfwidth=40.0)
    if cls == "vehicles":
        return +0.02 * hue_cos_window(h, center=250.0, halfwidth=60.0)
    if cls == "people":
        return -0.01 * hue_cos_window(h, center=0.0, halfwidth=45.0)
    return 0.0


M1_OKLAB = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)

M2_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)


def srgb_to_oklch(r: float, g: float, b: float):
    rl, gl, bl = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    lms = M1_OKLAB @ np.array([rl, gl, bl], dtype=np.float64)
    l_, m_, s_ = np.cbrt(lms)
    lab = M2_OKLAB @ np.array([l_, m_, s_], dtype=np.float64)
    L, a, bb = float(lab[0]), float(lab[1]), float(lab[2])
    C = float(math.hypot(a, bb))
    h = float(math.degrees(math.atan2(bb, a)) % 360.0) if C > 1e-12 else 0.0
    return L, C, h


def oklch_to_linear_srgb(L: float, C: float, h_deg: float):
    h = math.radians(h_deg % 360.0)
    a = C * math.cos(h)
    b = C * math.sin(h)

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return float(r), float(g), float(bb)


def in_gamut(rgb_lin) -> bool:
    r, g, b = rgb_lin
    return (0.0 <= r <= 1.0) and (0.0 <= g <= 1.0) and (0.0 <= b <= 1.0)


def gamut_map_chroma(L: float, C: float, h_deg: float, iters: int = 24):
    if in_gamut(oklch_to_linear_srgb(L, C, h_deg)):
        return C, False
    lo, hi = 0.0, max(0.0, C)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if in_gamut(oklch_to_linear_srgb(L, mid, h_deg)):
            lo = mid
        else:
            hi = mid
    return lo, True


def oklch_to_rgb255(L: float, C: float, h_deg: float):
    C_use, mapped = gamut_map_chroma(L, C, h_deg)
    r_lin, g_lin, b_lin = oklch_to_linear_srgb(L, C_use, h_deg)
    r = linear_to_srgb(max(0.0, min(1.0, r_lin)))
    g = linear_to_srgb(max(0.0, min(1.0, g_lin)))
    b = linear_to_srgb(max(0.0, min(1.0, b_lin)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255))), mapped




def build_logged_color_details(design_params: dict):
    """
    Build derived color details for the 3 semantic categories
    from the current design params.
    """
    specs = [
        ("vehicles", "alpha_vehicles", "t_vehicles", "hue_vehicles"),
        ("people", "alpha_people", "t_people", "hue_people"),
        ("traffic_signs", "alpha_traffic_signs", "t_traffic_signs", "hue_traffic_signs"),
    ]

    details = {}

    for cat, alpha_key, t_key, legacy_t_key in specs:
        alpha = float(design_params.get(alpha_key, 1.0))
        t = clamp01(float(design_params.get(t_key, design_params.get(legacy_t_key, 0.5))))

        (r, g, b), gamut_mapped = color_from_curves_3anchors(cat, t, OKLCH_ANCHORS_3)

        oklch_l, oklch_c, oklch_h = srgb_to_oklch(r / 255.0, g / 255.0, b / 255.0)

        details[cat] = {
            "param_alpha": round(alpha, 6),
            "param_t": round(t, 6),

            "r": int(r),
            "g": int(g),
            "b": int(b),
            "a": int(round(alpha * 255)),

            "oklch_l": round(oklch_l, 6),
            "oklch_c": round(oklch_c, 6),
            "oklch_h": round(oklch_h, 6),

            "gamut_mapped": int(bool(gamut_mapped)),
        }

    return details

@dataclass(frozen=True)
class ClassRules:
    L_min: float = 0.0
    L_max: float = 1.0
    C_min: float = 0.0
    C_max: float = 0.55
    kC_mid_boost: float = 0.0
    L_mid_boost: float = 0.0


@dataclass(frozen=True)
class OKLCHAnchors3:
    L: tuple[float, float, float]
    C: tuple[float, float, float]
    H: tuple[float, float, float]


MID_ANCHORS_OKLCH = {
    "people": (0.62795536, 0.25768331, 29.233885),
    "vehicles": (0.55, 0.20, 260.0),
    "traffic_signs": (0.80, 0.16, 95.0),
}

RANGE_EXPANSION = {
    "vehicles": {"L": (1.35, 1.35), "C": (1.50, 1.50), "H": (1.15, 1.15)},
    "people": {"L": (1.30, 1.35), "C": (1.35, 1.40), "H": (1.10, 1.10)},
    "traffic_signs": {"L": (1.30, 1.35), "C": (1.25, 1.30), "H": (1.10, 1.10)},
}

DEFAULT_RULES = {
    "vehicles": ClassRules(C_max=0.50, kC_mid_boost=0.04),
    "people": ClassRules(C_max=0.55, kC_mid_boost=0.18),
    "traffic_signs": ClassRules(C_max=0.45, kC_mid_boost=0.06),
}


def anchors_rgb_default():
    return {
        "vehicles": ((110, 130, 230), (108, 0, 204)),
        "people": ((224, 80, 150), (204, 68, 0)),
        "traffic_signs": ((214, 173, 91), (190, 190, 0)),
    }


def expand_around_mid(low: float, mid: float, high: float, s_low: float = 1.0, s_high: float = 1.0):
    low_new = mid + s_low * (low - mid)
    high_new = mid + s_high * (high - mid)
    return low_new, high_new


def expand_hue_around_mid(h_low: float, h_mid: float, h_high: float, s_low: float = 1.0, s_high: float = 1.0):
    d_low = hue_delta_deg(h_mid, h_low)
    d_high = hue_delta_deg(h_mid, h_high)
    h_low_new = (h_mid + s_low * d_low) % 360.0
    h_high_new = (h_mid + s_high * d_high) % 360.0
    return h_low_new, h_high_new


def build_oklch_anchors_from_rgb_3anchors(anchors_rgb, mid_oklch, rules, range_expansion=None):
    out = {}
    if range_expansion is None:
        range_expansion = RANGE_EXPANSION

    for cls, (low, high) in anchors_rgb.items():
        L0_disp, C0_disp, H0_disp = srgb_to_oklch(low[0] / 255.0, low[1] / 255.0, low[2] / 255.0)
        L1_disp, C1_disp, H1_disp = srgb_to_oklch(high[0] / 255.0, high[1] / 255.0, high[2] / 255.0)

        Lm_tgt, Cm_tgt, Hm = mid_oklch[cls]
        r = rules.get(cls, ClassRules())

        exp = range_expansion.get(cls, {})
        sL_low, sL_high = exp.get("L", (1.0, 1.0))
        sC_low, sC_high = exp.get("C", (1.0, 1.0))
        sH_low, sH_high = exp.get("H", (1.0, 1.0))

        L0_tgt, L1_tgt = expand_around_mid(L0_disp, Lm_tgt, L1_disp, sL_low, sL_high)
        C0_tgt, C1_tgt = expand_around_mid(C0_disp, Cm_tgt, C1_disp, sC_low, sC_high)
        H0_tgt, H1_tgt = expand_hue_around_mid(H0_disp, Hm, H1_disp, sH_low, sH_high)

        eps = 1e-6
        L0_tgt = max(r.L_min + eps, min(r.L_max - eps, L0_tgt))
        L1_tgt = max(r.L_min + eps, min(r.L_max - eps, L1_tgt))
        C0_tgt = max(r.C_min + eps, min(r.C_max - eps, C0_tgt))
        C1_tgt = max(r.C_min + eps, min(r.C_max - eps, C1_tgt))

        k0 = get_chroma_multiplier(cls, H0_tgt)
        b0 = get_lightness_bias(cls, H0_tgt)
        k1 = get_chroma_multiplier(cls, H1_tgt)
        b1 = get_lightness_bias(cls, H1_tgt)

        L0_raw = L0_tgt - b0
        C0_raw = C0_tgt / max(1e-12, k0)
        L1_raw = L1_tgt - b1
        C1_raw = C1_tgt / max(1e-12, k1)

        bm = bump_mid(0.5)
        k = get_chroma_multiplier(cls, Hm)
        b = get_lightness_bias(cls, Hm)

        Lm_raw = Lm_tgt - b - (r.L_mid_boost * bm)
        Cm_raw = Cm_tgt / max(1e-12, (k * (1.0 + r.kC_mid_boost * bm)))

        out[cls] = OKLCHAnchors3(
            L=(L0_raw, Lm_raw, L1_raw),
            C=(C0_raw, Cm_raw, C1_raw),
            H=(H0_tgt, Hm, H1_tgt),
        )

    return out


OKLCH_ANCHORS_3 = build_oklch_anchors_from_rgb_3anchors(
    anchors_rgb=anchors_rgb_default(),
    mid_oklch=MID_ANCHORS_OKLCH,
    rules=DEFAULT_RULES,
    range_expansion=RANGE_EXPANSION,
)


def color_from_curves_3anchors(cls: str, t: float, anchors_oklch, rules=None, gamma: float = 1.0):
    if rules is None:
        rules = DEFAULT_RULES

    t = clamp01(t ** gamma if gamma != 1.0 else t)
    anc = anchors_oklch[cls]

    L = quadratic_interp(t, *anc.L)
    C = quadratic_interp(t, *anc.C)
    H = quadratic_hue(t, *anc.H)

    r = rules.get(cls, ClassRules())
    bm = bump_mid(t)

    k = get_chroma_multiplier(cls, H)
    b = get_lightness_bias(cls, H)

    C2 = C * k * (1.0 + r.kC_mid_boost * bm)
    L2 = L + b + r.L_mid_boost * bm

    L2 = max(r.L_min, min(r.L_max, L2))
    C2 = max(r.C_min, min(r.C_max, C2))

    return oklch_to_rgb255(L2, C2, H)


def suggestion6_to_overlay_colors(suggestion, visible_categories, bounds):
    """
    suggestion = [a_v, a_p, a_t, t_v, t_p, t_s]
    hue_* slots are still reused as normalized t values in [0,1].
    """
    a_v, a_p, a_t, t_v, t_p, t_t = suggestion[:6]

    a_vehicles = 0.1 + 0.9 * clamp01(a_v)
    a_people = 0.1 + 0.9 * clamp01(a_p)
    a_signs = 0.1 + 0.9 * clamp01(a_t)

    a_vehicles_u8 = int(round(a_vehicles * 255))
    a_people_u8 = int(round(a_people * 255))
    a_signs_u8 = int(round(a_signs * 255))

    rgb_vehicles, _ = color_from_curves_3anchors("vehicles", clamp01(t_v), OKLCH_ANCHORS_3)
    rgb_people, _ = color_from_curves_3anchors("people", clamp01(t_p), OKLCH_ANCHORS_3)
    rgb_signs, _ = color_from_curves_3anchors("traffic_signs", clamp01(t_t), OKLCH_ANCHORS_3)

    colors_rgba_by_cat = {
        "vehicles": (*rgb_vehicles, a_vehicles_u8),
        "people": (*rgb_people, a_people_u8),
        "traffic_signs": (*rgb_signs, a_signs_u8),
    }

    overlay_colors = []
    for cat in visible_categories:
        rgba = colors_rgba_by_cat.get(cat, (0, 0, 0, 0))
        r, g, b, a = rgba

        r_low, r_high = bounds[cat]["r"]
        g_low, g_high = bounds[cat]["g"]
        b_low, b_high = bounds[cat]["b"]
        a_low, a_high = bounds[cat]["a"]

        r = int(max(r_low, min(r_high, r)))
        g = int(max(g_low, min(g_high, g)))
        b = int(max(b_low, min(b_high, b)))
        a = int(max(a_low, min(a_high, a)))

        overlay_colors.extend([r, g, b, a])

    return overlay_colors


def suggestion6_to_design_params(suggestion):
    """
    Stores the 6 scalars.
    """
    a_v, a_p, a_t, t_v, t_p, t_t = suggestion[:6]

    dp = {
        "alpha_vehicles": 0.1 + 0.9 * clamp01(a_v),
        "alpha_people": 0.1 + 0.9 * clamp01(a_p),
        "alpha_traffic_signs": 0.1 + 0.9 * clamp01(a_t),
        "t_vehicles": clamp01(t_v),
        "t_people": clamp01(t_p),
        "t_traffic_signs": clamp01(t_t),
    }
    return dp

def load_optimizer_options(model: str | None):
    base = 'static'
    if model:
        specific = os.path.join(base, f'optimizer_options_{model}.json')
        if os.path.exists(specific):
            with open(specific, 'r') as f:
                return json.load(f)
    with open(os.path.join(base, 'optimizer_options.json'), 'r') as f:
        return json.load(f)

def _ensure_study_state(reset_index: bool = True):
    """Populate session keys needed by the player for the CURRENT model."""
    # Build a stable per-model process id used for temp filenames, e.g. "12_A_ab12cd"
    session['process_user_id'] = f"{session.get('participant_id','p')}_{session.get('model','M')}_{uuid4().hex[:6]}"

    # Read and order the selected videos
    skipable, entries = _read_selection_file(VIDEO_SELECTION_FILE)
    ordered = [(f, int(pos)) for (f, pos) in entries if pos.isnumeric()]
    ordered.sort(key=lambda x: x[1])
    session['videos'] = [f for (f, _) in ordered]

    # Player flags / indices
    session['video_skipable'] = skipable
    if reset_index or 'current_video_index' not in session:
        session['current_video_index'] = 0

    # book-keeping
    session.setdefault('user_id', session.get('participant_id', 'NA'))
    session['early_end'] = False


def _current_video_iteration_progress() -> tuple[int, int]:
    if session.get("mode") == "mobo":
        total_iterations = int(session.get("mobo_total_iterations", MOBO_BASE_TRIALS_PER_SETTING)) + 1
        next_iteration = int(session.get("trial_idx", 0)) + 1
    else:
        total_iterations = int(STATIC_TRIALS_PER_SETTING)
        next_iteration = int(session.get("static_trial_idx", 0)) + 1

    total_iterations = max(1, total_iterations)
    next_iteration = max(1, min(next_iteration, total_iterations))
    return next_iteration, total_iterations


@app.route('/video')
def video_page():
    _touch_current_participant()
    session["rating_token"] = uuid4().hex
    cache_bust = f"{session.get('setting_id','')}_{session.get('trial_idx',0)}_{session.get('static_trial_idx',0)}"

    # STATIC: serve pre-colored file
    if session.get("mode") == "static" and session.get("use_precolored_static"):
        video_file_name = (
            STATIC_PRECOLORED_DIRECTORY + session.get("static_precolored_file", f"{session['reliability']}.mp4")
            + f"?v={cache_bust}"
        )
    else:
        # MOBO (or fallback): serve generated per-user file
        video_file_name = (
            model_path(VIDEO_DIRECTORY) + session['process_user_id'] + ".mp4"
            + f"?v={cache_bust}"
        )

    return render_template(
        'video_skipable.html' if session['video_skipable'] else 'video_not_skipable.html',
        video_file_name=video_file_name,
    )



@app.route('/rating')
def rating_page():
    _touch_current_participant()
    # Auf dieser Seite kann der Nutzer über Slider seine Bewertung abgeben.
    # Die Bewertung wird unter seiner process_user_id abgespeichert
    os.path.exists(os.path.join(os.getcwd(), 'new_folder', 'file.txt'))
    return render_template(
        'rating.html',
        process_user_id=session['process_user_id'],
        skipable=session['video_skipable'],
        rating_token=session.get("rating_token", ""),
    )
@app.route('/return_to_video', methods=['POST'])
def return_to_video():
    # Bevor es zum Video zurückgeht wird der aktuelle Zustand beim Fragebogen zwischengespeichert
    _touch_current_participant()
    ratings = request.form.to_dict()
    session['ratings'] = ratings
    return 'Ratings saved'

@app.route('/process_sliders', methods=['POST'])
def process_sliders():
    _touch_current_participant()
    payload = request.get_json(silent=True)
    if isinstance(payload, dict):
        sr = payload.get("values")
        rating_token = payload.get("rating_token")
    else:
        sr = payload  # legacy shape: [trust_slider, mental_demand_raw, aesthetics_raw]
        rating_token = request.headers.get("X-Rating-Token")

    if not isinstance(sr, list) or len(sr) < 3:
        return jsonify({"status": "error", "message": "invalid rating payload"}), 400

    try:
        trust_slider = float(sr[0])        # 0..100
        mentalload_raw = float(sr[1])      # 0..100
        aesthetik = float(sr[2])           # 1..7
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "invalid rating values"}), 400

    expected_rating_token = str(session.get("rating_token", "")).strip()
    received_rating_token = str(rating_token or "").strip()
    if not expected_rating_token or received_rating_token != expected_rating_token:
        return jsonify({
            "status": "stale_rating_page",
            "message": "This rating page is no longer valid.",
        }), 409

    if not _reserve_rating_submission(rating_token):
        return jsonify({
            "status": "duplicate_submission",
            "message": "Rating already submitted for this video.",
        }), 409

    session.pop("rating_token", None)

    # values exact order from rating.html
    trust_norm = trust_slider / 100.0
    mental_norm = mentalload_raw / 100.0
    aesthetic_score = (aesthetik - 1.0) / 6.0

    reliability_key = session.get("reliability")
    if reliability_key not in RELIABILITY_VALUES:
        raise RuntimeError(f"Missing/invalid reliability label in session: {reliability_key}")
    R = RELIABILITY_VALUES[reliability_key]
    signed_trust_calibration_error = trust_norm - R
    trust_calibration_error = ((trust_norm - R) ** 2) / max(R**2, (1.0 - R)**2)
    values = [
        trust_calibration_error,
        mental_norm,
        aesthetic_score,
    ]

    #  store raw answers + derived objectives in session 
    session["q_trust_slider"] = trust_slider
    session["q_mentalload_raw"] = mentalload_raw
    session["q_aesthetics_raw"] = aesthetik
    session["trust_norm"] = trust_norm
    session["reliability_R"] = R
    session["signed_trust_calibration_error"] = signed_trust_calibration_error
    session["calibration_error_abs"] = abs(trust_norm - R)  
    session["obj_trust_calibration_error"] = trust_calibration_error
    session["obj_aesthetics"] = aesthetic_score
    session["obj_mental_demand"] = mental_norm
    # Compatibility-only aliases for legacy exports.
    session["obj_calibration"] = trust_calibration_error
    session["obj_mental_score"] = 1.0 - mental_norm
    
    # (store_results currently expects 6 fields)
    values_unnormalized = [
        trust_slider,     # result_trust
        None,             # result_understanding (removed)
        mentalload_raw,   # result_mentalload
        None,             # result_safety (removed)
        aesthetik,        # result_aesthetics
        None,             # result_acceptance (removed)
    ]

    # Save which video was JUST rated (before we advance the index)
    # always the same video in every iteration
    session["rated_video_index"] = 0
    session["current_video_index"] = 0

    # keep a stable name (either hardcode or take first selected)
    session["rated_video"] = session["videos"][0] if session.get("videos") else "morning_video_01.mp4"

    session["trial_idx"] = session.get("trial_idx", 0) + 1

    session['ratings'] = []

    mode = session.get("mode", "mobo")
    if mode == "static":
        return _handle_static_step(values, values_unnormalized)
    else:
        return _handle_mobo_step(values, values_unnormalized)

    

#STATIC_TRIALS_PER_SETTING = 5  # number of trials per STATIC setting


def _handle_static_step(values, values_unnormalized):
    session['static_trial_idx'] = session.get('static_trial_idx', 0) + 1

    # log results
    store_results(values_unnormalized, is_static=True)
    v2_log_iteration(is_static=True)

    # end after N static trials
    if session['static_trial_idx'] >= STATIC_TRIALS_PER_SETTING:
        return _finish_setting_and_maybe_advance()

    # continue: nothing to render, video stays the same precolored file
    return jsonify({
        'message': 'Values received and processed successfully',
        'redirect': url_for("loading_current_setting"),
    })


def _current_mobo_base_trial_limit() -> int:
    opt = optimizers.get(session.get("process_user_id"))
    if opt is not None:
        try:
            return int(opt.num_iterations)
        except Exception:
            pass
    return int(session.get("mobo_total_iterations", MOBO_BASE_TRIALS_PER_SETTING))


def _get_replay_parameter_values() -> list[float]:
    raw_values = session.get("mobo_replay_parameter_values") or {}
    ordered_values = []
    for idx, official_name in enumerate(OPTIMIZER_PARAMETER_NAMES):
        legacy_name = LEGACY_OPTIMIZER_PARAMETER_NAMES[idx]
        raw_value = raw_values.get(official_name, raw_values.get(legacy_name))
        if raw_value is None:
            raise KeyError(f"Missing replay parameter value for '{official_name}'.")
        ordered_values.append(float(raw_value))
    return ordered_values


def _handle_mobo_step(values, values_unnormalized):
    """
    Handle one rating step in a MOBO setting (with optimizer).

    - If final_iteration or double-perfect: finish this setting.
    - If first perfect: repeat video with same overlay.
    - Else: update optimizer, get new overlay, recolor next video segment.
    """
    # End of setting: double-perfect OR optimizer ran out of iterations
    # if (min(values) == 1 and session.get('early_end')) \
    #    or optimizers[session['process_user_id']].final_iteration_reached:
    #     return _finish_setting_and_maybe_advance()

    # # First perfect rating: mark early_end and replay same overlay
    # elif min(values) == 1:
    #     session['early_end'] = True
    #     category_colors = {
    #         tuple(int(x) for x in key.strip('()').split(',')): value
    #         for key, value in session['category_colors'].items()
    #     }
    #     color_video(
    #         session['videos'][session['current_video_index']],
    #         session["process_user_id"] + ".mp4",
    #         ORIG_VIDEOS_DIRECTORY,
    #         model_path(VIDEO_DIRECTORY),
    #         model_path(SEGMENTATION_DIRECTORY),
    #         category_colors,
    #         session['visible_categories'],
    #         session['overlay_colors'],
    #         session['bounds']
    #     )
    #     time.sleep(1)
    #     return jsonify({'message': 'Values received and processed successfully'})

    process_user_id = session.get("process_user_id")
    opt = optimizers.get(process_user_id)
    if opt is None:
        # If optimizer was already cleaned up (e.g., after finishing setting),
        # return the next redirect instead of crashing.
        next_url = (
            url_for("post_setting")
            if session.get("post_setting_required", False)
            else url_for("instruction_current_setting")
        )
        return jsonify({"status": "setting_finished", "redirect": next_url})

    # Mark whether the video that was just rated is the replay
    is_replay = bool(session.get("mobo_replay_active", False))

    # Log the rating (base or replay)
    store_results(values_unnormalized, is_static=False)
    v2_log_iteration(is_static=False)

    # If the rated video was the replay (N+1), finish the setting now
    if is_replay:
        try:
            opt.record_final_design_feedback(
                values,
                parameter_values=_get_replay_parameter_values(),
                iteration=int(session.get("trial_idx", 0)),
            )
        except Exception as e:
            print(f"[optimizer] warning: could not persist final-design feedback: {e}")
        return _finish_setting_and_maybe_advance()

    # Base-trial counter increments only on base trials
    session["mobo_trial_idx"] = session.get("mobo_trial_idx", 0) + 1

    # If base trials are finished, prepare the replay video using the best iteration
    if session["mobo_trial_idx"] >= _current_mobo_base_trial_limit():
        try:
            # Final base-trial feedback is not followed by a new suggestion call,
            # so we persist it explicitly into optimizer logs/state.
            opt.record_feedback_only(values)
        except Exception as e:
            print(f"[optimizer] warning: could not persist final base feedback: {e}")

        obs_csv_path = os.path.join(_v2_setting_dir(), "observations_evolution.csv")
        selection = _select_final_design_from_observations(obs_csv_path)
        if selection is None:
            # Final-design selector failed; finish the setting without replay.
            return _finish_setting_and_maybe_advance()

        _v2_save_best_selection(selection)

        session["mobo_replay_active"] = True
        session["mobo_replay_of_iteration"] = selection["iteration"]
        session["mobo_best_compromise_score"] = selection["compromise_score"]
        session["mobo_replay_parameter_values"] = selection["parameter_values"]

        # set overlay to the best design params and render replay video
        session["design_params"] = selection["design_params"]
        session["overlay_colors"] = design_params_to_overlay_colors(
            session["design_params"],
            session["visible_categories"],
            session["bounds"]
        )

        category_colors = {
            tuple(int(x) for x in key.strip('()').split(',')): value
            for key, value in session['category_colors'].items()
        }

        color_video(
            session['videos'][session['current_video_index']],
            session["process_user_id"] + ".mp4",
            ORIG_VIDEOS_DIRECTORY,
            model_path(VIDEO_DIRECTORY),
            model_path(SEGMENTATION_DIRECTORY),
            category_colors,
            session['visible_categories'],
            session['overlay_colors'],
            session['bounds'],
            segmentation_frames=load_segmentation_frames_fast(
                model_path(SEGMENTATION_DIRECTORY)
                + session['videos'][session['current_video_index']].replace('.mp4', '.json')
            ),
            use_cuda=USE_CUDA_OVERLAY,
            batch_size=CUDA_BATCH_SIZE,
            use_nvenc=USE_NVENC,
        )

        return jsonify({
            'message': 'Final replay prepared',
            'redirect': url_for("loading_current_setting"),
        })

    # Otherwise continue normal MOBO optimization to create the next base video
    suggestion = opt.get_parameter_suggestion(values)
    session["design_params"] = suggestion6_to_design_params(suggestion)
    session["overlay_colors"] = suggestion6_to_overlay_colors(
        suggestion, session["visible_categories"], session["bounds"]
    )

    category_colors = {
        tuple(int(x) for x in key.strip('()').split(',')): value
        for key, value in session['category_colors'].items()
    }

    color_video(
        session['videos'][session['current_video_index']],
        session["process_user_id"] + ".mp4",
        ORIG_VIDEOS_DIRECTORY,
        model_path(VIDEO_DIRECTORY),
        model_path(SEGMENTATION_DIRECTORY),
        category_colors,
        session['visible_categories'],
        session['overlay_colors'],
        session['bounds'],
        segmentation_frames=load_segmentation_frames_fast(
            model_path(SEGMENTATION_DIRECTORY)
            + session['videos'][session['current_video_index']].replace('.mp4', '.json')
        ),
        use_cuda=USE_CUDA_OVERLAY,
        batch_size=CUDA_BATCH_SIZE,
        use_nvenc=USE_NVENC,
    )

    return jsonify({
        'message': 'Values received and processed successfully',
        'redirect': url_for("loading_current_setting"),
    })

def _select_final_design_from_observations(obs_csv_path: str):
    if not os.path.exists(obs_csv_path):
        return None

    parameter_columns = list(OPTIMIZER_PARAMETER_NAMES)
    objective_columns = list(OPTIMIZER_OBJECTIVE_NAMES)

    try:
        result = select_final_design(
            csv_path=obs_csv_path,
            user_id=str(session.get("participant_id", "-1")),
            condition_id=str(session.get("setting_id", "-1")),
            group_id=str(session.get("group_id", "-1")),
            parameter_columns=parameter_columns,
            objective_columns=objective_columns,
            parameter_column_aliases=OPTIMIZER_PARAMETER_ALIASES,
            objective_column_aliases=OPTIMIZER_OBJECTIVE_ALIASES,
            objective_smaller_is_better=[True, True, False],
            parameter_bounds=[(0.0, 1.0)] * len(parameter_columns),
            distance_epsilon=1e-8,
            maximin_epsilon=1e-8,
            aggression_epsilon=1e-8,
        )
    except FinalDesignSelectionError as e:
        print(f"[final-design-selector] warning: {e}")
        return None
    except Exception as e:
        print(f"[final-design-selector] warning: unexpected error: {e}")
        return None

    try:
        suggestion = np.array(
            [float(result.parameter_values[k]) for k in parameter_columns],
            dtype=np.float64,
        )
    except Exception as e:
        print(f"[final-design-selector] warning: invalid parameter values in selection: {e}")
        return None

    return {
        "iteration": int(result.iteration),
        "compromise_score": float(result.utopia_distance),
        "utopia_distance": float(result.utopia_distance),
        "maximin": float(result.maximin),
        "aggression": float(result.aggression),
        "parameter_values": {k: float(v) for k, v in result.parameter_values.items()},
        "objective_values": {k: float(v) for k, v in result.objective_values.items()},
        "design_params": suggestion6_to_design_params(suggestion),
        "source_csv_path": result.source_csv_path,
    }


def _v2_save_best_selection(selection: dict):
    out_path = os.path.join(_v2_setting_dir(), "best_selection.json")
    write_json_locked(out_path, selection)


def _finish_setting_and_maybe_advance():
    """
    - Clean up optimizer (if MOBO).
    - Delete current temp video.
    - Advance to next setting in settings_order, or finish session.
    """

    process_user_id = session.get("process_user_id")

    # only delete generated videos (MOBO)
    if not (session.get("mode") == "static" and session.get("use_precolored_static")):
        if process_user_id:
            tmp_video = os.path.join(model_path(VIDEO_DIRECTORY), process_user_id + ".mp4")
            if os.path.exists(tmp_video):
                os.remove(tmp_video)


    # 1) Clean up optimizer & temp video
    if session.get("mode") == "mobo":
        opt = optimizers.get(session.get('process_user_id'))
        if opt is not None:
            try:
                opt.finalize(
                    final_design=session.get("design_params", {}),
                    extra_state={
                        "replay_of_iteration": session.get("mobo_replay_of_iteration", ""),
                        "best_compromise_score": session.get("mobo_best_compromise_score", ""),
                    },
                )
            except Exception as e:
                print(f"[optimizer] warning: finalize failed: {e}")
        try:
            del optimizers[session['process_user_id']]
        except KeyError:
            pass

    try:
        os.remove(os.path.join(model_path(VIDEO_DIRECTORY),
                               f"{session['process_user_id']}.mp4"))
    except FileNotFoundError:
        pass

    # Optional: clear static trial counter when leaving a setting
    session.pop('static_trial_idx', None)

    # Require post-setting questionnaire before moving on
    session["post_setting_required"] = True
    update_participant_meta(
        current_setting_id=session.get("setting_id"),
        current_condition=session.get("condition_label"),
        completed_settings=_completed_settings_snapshot(),
    )
    log_participant_event("setting_finished")
    return jsonify({"status": "setting_finished", "redirect": url_for("post_setting")})


def store_results(values_unused, is_static: bool = False):
    """
    Store one trial into RESULTS_FILE.

    We log:
    - identifiers (condition, reliability, mode, model, video, ids, timestamps, setting)
    - raw answers (3)
    - explicit objectives (3) + calibration gap
    - overlay parameters (same as before)
    - replay metadata for MOBO final trial
    """
    if not ENABLE_LEGACY_RESULTS_CSV:
        return

    process_id = session.get("process_user_id", "NA")
    user_id = session.get("user_id", "NA")
    setting_id = session.get("setting_id", "NA")
    reliability = session.get("reliability", "NA")
    mode = session.get("mode", "mobo")
    model = session.get("model", "NA")

    condition = session.get("condition_label") or _condition_label_from_parts(
        setting_id=setting_id,
        reliability=reliability,
        mode=mode,
    )

    # Optimizer (if any)
    opt = optimizers.get(process_id)

    # Iteration numbering:
    # - MOBO: use sequential trial counter within the setting (1..N+1)
    # - STATIC: use static_trial_idx (1..N+1)
    if (not is_static) and (mode == "mobo"):
        iteration = int(session.get("trial_idx", 0))  # incremented in process_sliders()
        iteration_phase = "replay" if session.get("mobo_replay_active", False) else "base"
        replay_of_iteration = session.get("mobo_replay_of_iteration", "")
        best_compromise_score = session.get("mobo_best_compromise_score", "")
    else:
        iteration = int(session.get("static_trial_idx", 0))
        iteration_phase = "base"
        replay_of_iteration = ""
        best_compromise_score = ""

    data = {
        # identifiers
        "condition": condition,
        "setting_id": setting_id,
        "user_id": user_id,
        "internal_user_id": process_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "iteration": iteration,

        # replay metadata (only meaningful for MOBO replay row)
        "iteration_phase": iteration_phase,
        "replay_of_iteration": replay_of_iteration,
        "best_compromise_score": best_compromise_score,

        # raw answered questions (3)
        "q_trust_slider": session.get("q_trust_slider", "Null"),
        "q_mentalload_raw": session.get("q_mentalload_raw", "Null"),
        "q_aesthetics_raw": session.get("q_aesthetics_raw", "Null"),

        # explicit objective-related fields
        "trust_norm": session.get("trust_norm", "Null"),
        "reliability_R": session.get("reliability_R", "Null"),
        "signed_trust_calibration_error": session.get("signed_trust_calibration_error", "Null"),
        "obj_trust_calibration_error": session.get("obj_trust_calibration_error", "Null"),
        "obj_mental_demand": session.get("obj_mental_demand", "Null"),
        "obj_calibration": session.get("obj_calibration", "Null"),
        "obj_aesthetics": session.get("obj_aesthetics", "Null"),
        "obj_mental_score": session.get("obj_mental_score", "Null"),
    }

    # optimizer options (only if MOBO and available)
    if (not is_static) and (opt is not None):
        try:
            for k, v in opt.options_dict.items():
                data[k] = v
        except Exception:
            pass

    # design params (6)
    dp = session.get("design_params", {}) or {}
    data.update({
        "alpha_vehicles": dp.get("alpha_vehicles", ""),
        "alpha_people": dp.get("alpha_people", ""),
        "alpha_traffic_signs": dp.get("alpha_traffic_signs", ""),
        "t_vehicles": dp.get("t_vehicles", dp.get("hue_vehicles", "")),
        "t_people": dp.get("t_people", dp.get("hue_people", "")),
        "t_traffic_signs": dp.get("t_traffic_signs", dp.get("hue_traffic_signs", "")),
        "hue_vehicles": dp.get("hue_vehicles", dp.get("t_vehicles", "")),
        "hue_people": dp.get("hue_people", dp.get("t_people", "")),
        "hue_traffic_signs": dp.get("hue_traffic_signs", dp.get("t_traffic_signs", "")),
    })

    # overlay RGBA per visible category
    visible = session.get("visible_categories", []) or []
    overlay = session.get("overlay_colors", []) or []

    for i, category in enumerate(visible):
        safe_name = str(category).translate(str.maketrans(" -.:,;#'+*/|\\(){}[]=!?", "_" * 22))

        def _val(idx):
            try:
                v = overlay[idx]
            except Exception:
                return "Null"
            return round(v, 3) if isinstance(v, (int, float)) else "Null"

        data[f"{safe_name}_r"] = _val(i * 4 + 0)
        data[f"{safe_name}_g"] = _val(i * 4 + 1)
        data[f"{safe_name}_b"] = _val(i * 4 + 2)
        data[f"{safe_name}_a"] = _val(i * 4 + 3)

    # write CSV (keep old rows, ignore extra columns safely)
    file_exists = os.path.isfile(RESULTS_FILE)
    all_data = []
    if file_exists:
        with open(RESULTS_FILE, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            all_data = list(reader)

    headers = list(data.keys())

    with open(RESULTS_FILE, mode="w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            restval="Null",
            extrasaction="ignore",
        )
        writer.writeheader()
        if all_data:
            writer.writerows(all_data)
        writer.writerow(data)




# -------------------- v2 per-participant saving (new, non-breaking) --------------------
def _v2_safe_name(s: str) -> str:
    """Make a filesystem-safe name (keeps alnum, '_' and '-' only)."""
    s = str(s) if s is not None else "NA"
    s = s.strip()
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "NA"


def _v2_participant_dir() -> str:
    pid = _v2_safe_name(session.get("participant_id", "NA"))
    return os.path.join(RESULTS_V2_USERS_DIR, pid)


def _v2_setting_folder_name() -> str:
    setting_id = session.get("setting_id", "NA")
    reliability = session.get("reliability", "NA")
    mode = session.get("mode", "NA")       # 'static' or 'mobo'
    condition = session.get("condition_label") or _condition_label_from_parts(
        setting_id=setting_id,
        reliability=reliability,
        mode=mode,
    )
    return _v2_safe_name(f"{setting_id}__{condition}")


def _v2_setting_dir() -> str:
    return os.path.join(_v2_participant_dir(), _v2_setting_folder_name())


def _participant_dir_for(participant_id: str | None = None) -> str:
    pid = _v2_safe_name(participant_id if participant_id is not None else session.get("participant_id", "NA"))
    return os.path.join(RESULTS_V2_USERS_DIR, pid)


def _participant_event_log_path(participant_id: str | None = None) -> str:
    return os.path.join(_participant_dir_for(participant_id), "event_log.jsonl")


def _participant_meta_path(participant_id: str | None = None) -> str:
    return os.path.join(_participant_dir_for(participant_id), "study_meta.json")


def _completed_settings_snapshot() -> list[str]:
    settings_order = list(session.get("settings_order", []) or [])
    try:
        idx = int(session.get("settings_idx", 0))
    except Exception:
        idx = 0
    idx = max(0, min(idx, len(settings_order)))
    return settings_order[:idx]


def log_participant_event(event_type: str, **extra_fields):
    try:
        participant_id = str(extra_fields.pop("participant_id", session.get("participant_id", "NA")))
        if participant_id == "NA":
            return

        group_id = extra_fields.pop("group_id", session.get("group_id", ""))
        settings_order = extra_fields.pop("settings_order", session.get("settings_order", []) or [])
        setting_id = extra_fields.pop("setting_id", session.get("setting_id"))
        reliability = extra_fields.pop("reliability", session.get("reliability"))
        mode = extra_fields.pop("mode", session.get("mode"))
        condition = extra_fields.pop("condition", session.get("condition_label"))
        process_user_id = extra_fields.pop("process_user_id", session.get("process_user_id"))

        if not condition and (setting_id or reliability or mode):
            condition = _condition_label_from_parts(
                setting_id=setting_id,
                reliability=reliability,
                mode=mode,
            )

        payload = {
            "timestamp": _timestamp_iso(),
            "event_type": event_type,
            "participant_id": participant_id,
            "sona_id": get_current_sona_id(),
            "group_id": str(group_id) if group_id is not None else "",
            "settings_order": list(settings_order) if settings_order else [],
            "setting_id": setting_id,
            "condition": condition,
            "mode": mode,
            "process_user_id": process_user_id,
        }
        payload.update(extra_fields)
        append_jsonl_locked(_participant_event_log_path(participant_id), payload)
    except Exception as e:
        print(f"[event-log] warning: could not append event '{event_type}': {e}")


def update_participant_meta(participant_id: str | None = None, **updates):
    try:
        participant_id = str(participant_id if participant_id is not None else session.get("participant_id", "NA"))
        if participant_id == "NA":
            return

        session_pid = str(session.get("participant_id", "NA"))
        use_session_state = session_pid == participant_id
        meta_path = _participant_meta_path(participant_id)
        meta_lock = get_path_lock(meta_path)

        with meta_lock:
            existing = {}
            if os.path.exists(meta_path) and os.path.getsize(meta_path) > 0:
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        existing = loaded
                except Exception:
                    existing = {}

            settings_order = updates.pop(
                "settings_order",
                (list(session.get("settings_order", []) or []) if use_session_state else existing.get("settings_order", [])),
            )
            group_id = updates.pop(
                "group_id",
                (session.get("group_id", "") if use_session_state else existing.get("group_id", "")),
            )
            current_setting_id = updates.pop(
                "current_setting_id",
                (session.get("setting_id") if use_session_state else existing.get("current_setting_id")),
            )
            current_condition = updates.pop(
                "current_condition",
                ((session.get("condition_label") if use_session_state else existing.get("current_condition"))),
            )
            if not current_condition and current_setting_id:
                current_condition = _condition_label_from_parts(
                    setting_id=current_setting_id,
                    reliability=(session.get("reliability") if use_session_state else existing.get("reliability")),
                    mode=(session.get("mode") if use_session_state else existing.get("mode")),
                )

            completed_settings = updates.pop(
                "completed_settings",
                (_completed_settings_snapshot() if use_session_state else existing.get("completed_settings", [])),
            )

            sona_id = updates.pop(
                "sona_id",
                (get_current_sona_id() if use_session_state else existing.get("sona_id", "NULL")),
            )

            meta = {
                "participant_id": participant_id,
                "sona_id": normalize_sona_id(sona_id),
                "group_id": str(group_id) if group_id is not None else "",
                "settings_order": list(settings_order) if settings_order else [],
                "started_via": existing.get("started_via"),
                "study_started_at": existing.get("study_started_at"),
                "study_finished_at": existing.get("study_finished_at"),
                "status": existing.get("status", "in_progress"),
                "pre_study_done": bool(session.get("pre_study_done", existing.get("pre_study_done", False)))
                if use_session_state
                else bool(existing.get("pre_study_done", False)),
                "post_study_done": bool(existing.get("post_study_done", False)),
                "current_setting_id": current_setting_id,
                "current_condition": current_condition,
                "completed_settings": list(completed_settings) if completed_settings else [],
                "last_event_at": existing.get("last_event_at"),
                "lock_active": _participant_is_active(participant_id),
                "participant_lock_token_present": bool(session.get("participant_lock_token"))
                if use_session_state
                else bool(existing.get("participant_lock_token_present", False)),
            }

            meta.update(updates)

            if meta.get("settings_order") is None:
                meta["settings_order"] = []
            else:
                meta["settings_order"] = list(meta["settings_order"])

            if meta.get("completed_settings") is None:
                meta["completed_settings"] = []
            else:
                meta["completed_settings"] = list(meta["completed_settings"])

            if "last_event_at" not in updates:
                meta["last_event_at"] = _timestamp_iso()

            write_json_locked(meta_path, meta)
    except Exception as e:
        print(f"[study-meta] warning: could not update meta for participant {participant_id}: {e}")


def init_participant_meta(*, started_via: str):
    update_participant_meta(
        started_via=started_via,
        study_started_at=_timestamp_iso(),
        study_finished_at=None,
        status="in_progress",
        pre_study_done=bool(session.get("pre_study_done", False)),
        post_study_done=False,
        current_setting_id=session.get("setting_id"),
        current_condition=session.get("condition_label"),
        completed_settings=_completed_settings_snapshot(),
        lock_active=_participant_is_active(session.get("participant_id", "NA")),
        participant_lock_token_present=bool(session.get("participant_lock_token")),
    )


def _v2_append_csv_row(csv_path: str, row: dict):
    """Append one row to a CSV file. If headers change, we rewrite safely."""
    append_csv_row_locked(csv_path, row)


def _v2_append_iteration_row_once(csv_path: str, row: dict) -> bool:
    """Append a v2 iteration row unless the same participant/setting/iteration already exists."""
    abs_path = os.path.abspath(csv_path)
    path_lock = get_path_lock(abs_path)

    participant_id = str(row.get("participant_id", "")).strip()
    setting_id = str(row.get("setting_id", "")).strip()
    iteration = str(row.get("iteration", "")).strip()

    with path_lock:
        if os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
            with open(abs_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for existing_row in reader:
                    if not existing_row:
                        continue
                    if (
                        str(existing_row.get("participant_id", "")).strip() == participant_id
                        and str(existing_row.get("setting_id", "")).strip() == setting_id
                        and str(existing_row.get("iteration", "")).strip() == iteration
                    ):
                        return False

        append_csv_row_locked(abs_path, row)
        return True


def v2_build_iteration_row(is_static: bool) -> dict:
    """Build one clean iteration row for results_v2/.../iterations.csv."""
    process_id = session.get("process_user_id", "NA")
    participant_id = session.get("participant_id", "NA")

    setting_id = session.get("setting_id", "NA")
    reliability = session.get("reliability", "NA")
    mode = session.get("mode", "mobo")

    condition = session.get("condition_label") or _condition_label_from_parts(
        setting_id=setting_id,
        reliability=reliability,
        mode=mode,
    )

    opt = optimizers.get(process_id)

    # iteration only
    if (not is_static) and (mode == "mobo"):
        iteration = int(session.get("trial_idx", 0))
    else:
        iteration = int(session.get("static_trial_idx", 0))

    data = {
        "participant_id": participant_id,
        "sona_id": get_current_sona_id(),
        "setting_id": setting_id,
        "reliability": reliability,
        "mode": mode,
        "condition": condition,

        "internal_user_id": process_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "iteration": iteration,

        # raw answers
        "q_trust_slider": session.get("q_trust_slider", "Null"),
        "q_mentalload_raw": session.get("q_mentalload_raw", "Null"),
        "q_aesthetics_raw": session.get("q_aesthetics_raw", "Null"),

        # objective fields
        "trust_norm": session.get("trust_norm", "Null"),
        "reliability_R": session.get("reliability_R", "Null"),
        "signed_trust_calibration_error": session.get("signed_trust_calibration_error", "Null"),
        "obj_trust_calibration_error": session.get("obj_trust_calibration_error", "Null"),
        "obj_aesthetics": session.get("obj_aesthetics", "Null"),
        "obj_mental_demand": session.get("obj_mental_demand", "Null"),
    }

    # optimizer options (MOBO only)
    if (not is_static) and (opt is not None):
        try:
            for k, v in opt.options_dict.items():
                data[k] = v
        except Exception:
            pass

    # design params: save clean names in CSV
    dp = session.get("design_params", {}) or {}
    data.update({
        "alpha_vehicles": dp.get("alpha_vehicles", ""),
        "alpha_people": dp.get("alpha_people", ""),
        "alpha_traffic_signs": dp.get("alpha_traffic_signs", ""),
        "t_vehicles": dp.get("t_vehicles", dp.get("hue_vehicles", "")),
        "t_people": dp.get("t_people", dp.get("hue_people", "")),
        "t_traffic_signs": dp.get("t_traffic_signs", dp.get("hue_traffic_signs", "")),
    })

    visible = session.get("visible_categories", []) or []
    overlay = session.get("overlay_colors", []) or []

    overlay_by_cat = {}

    for i, category in enumerate(visible):
        safe_name = str(category).translate(
            str.maketrans(" -.:,;#'+*/|\\(){}[]=!?", "_" * 22)
        )

        def _val(idx):
            try:
                v = overlay[idx]
            except Exception:
                return "Null"
            return round(v, 3) if isinstance(v, (int, float)) else "Null"

        r = _val(i * 4 + 0)
        g = _val(i * 4 + 1)
        b = _val(i * 4 + 2)
        a = _val(i * 4 + 3)

        data[f"{safe_name}_r"] = r
        data[f"{safe_name}_g"] = g
        data[f"{safe_name}_b"] = b
        data[f"{safe_name}_a"] = a

        overlay_by_cat[safe_name] = (r, g, b, a)

    # OKLCH from the actually displayed overlay colors
    for cat in ["vehicles", "people", "traffic_signs"]:
        rgba = overlay_by_cat.get(cat)

        if rgba is None:
            data[f"{cat}_oklch_l"] = ""
            data[f"{cat}_oklch_c"] = ""
            data[f"{cat}_oklch_h"] = ""
            continue

        r, g, b, a = rgba

        if r == "Null" or g == "Null" or b == "Null":
            data[f"{cat}_oklch_l"] = ""
            data[f"{cat}_oklch_c"] = ""
            data[f"{cat}_oklch_h"] = ""
            continue

        L, C, H = srgb_to_oklch(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0)
        data[f"{cat}_oklch_l"] = round(L, 6)
        data[f"{cat}_oklch_c"] = round(C, 6)
        data[f"{cat}_oklch_h"] = round(H, 6)

    return data


def v2_log_iteration(is_static: bool):
    """Log one rating iteration into results_v2/<user>/<setting>/iterations.csv."""
    try:
        setting_dir = _v2_setting_dir()
        os.makedirs(setting_dir, exist_ok=True)

        csv_path = os.path.join(setting_dir, "iterations.csv")
        row = v2_build_iteration_row(is_static=is_static)
        _v2_append_iteration_row_once(csv_path, row)
    except Exception as e:
        # Never break the study if v2 logging fails
        print(f"[v2] warning: could not log iteration: {e}")

def _v2_write_single_row(csv_path: str, row: dict):
    """Overwrite CSV with a single row (used for one-time questionnaires)."""
    write_single_row_csv_locked(csv_path, row)


def v2_save_pre_study(payload: dict):
    """Save pre-study answers into results_v2/<pid>/pre_study.csv"""
    pdir = _v2_participant_dir()
    os.makedirs(pdir, exist_ok=True)

    row = {
        "participant_id": session.get("participant_id", "NA"),
        "sona_id": get_current_sona_id(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # store exactly what the HTML sends (keys match your radio names)
    for k, v in (payload or {}).items():
        row[k] = v

    out_path = os.path.join(pdir, "pre_study.csv")
    _v2_write_single_row(out_path, row)

def v2_save_post_setting(payload: dict):
    """Save post-setting answers into results_v2/<pid>/<setting>/post_setting.csv"""
    setting_dir = _v2_setting_dir()
    os.makedirs(setting_dir, exist_ok=True)

    row = {
        "participant_id": session.get("participant_id", "NA"),
        "sona_id": get_current_sona_id(),
        "setting_id": session.get("setting_id", "NA"),
        "reliability": session.get("reliability", "NA"),
        "mode": session.get("mode", "NA"),
        "condition": session.get("condition_label") or _condition_label_from_parts(
            setting_id=session.get("setting_id", "NA"),
            reliability=session.get("reliability", "NA"),
            mode=session.get("mode", "NA"),
        ),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    for k, v in (payload or {}).items():
        row[k] = v

    out_path = os.path.join(setting_dir, "post_setting.csv")
    _v2_write_single_row(out_path, row)

def v2_save_post_study(payload: dict):
    """Save post-study answers into results_v2/<pid>/post_study.csv"""
    pdir = _v2_participant_dir()
    os.makedirs(pdir, exist_ok=True)

    row = {
        "participant_id": session.get("participant_id", "NA"),
        "sona_id": get_current_sona_id(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        #"mode_preference": (payload or {}).get("mode_preference", ""),
        "post_study_comment": (payload or {}).get("post_study_comment", ""),
    }

    out_path = os.path.join(pdir, "post_study.csv")
    _v2_write_single_row(out_path, row)


def v2_save_post_study_demographics(payload: dict):
    """Save demographics into results_v2/<pid>/post_study_demographics.csv"""
    pdir = _v2_participant_dir()
    os.makedirs(pdir, exist_ok=True)

    row = {
        "participant_id": session.get("participant_id", "NA"),
        "sona_id": get_current_sona_id(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "age": (payload or {}).get("age", ""),
        "gender": (payload or {}).get("gender", ""),                 # optional
        "gender_self": (payload or {}).get("gender_self", ""),       # optional
        "education": (payload or {}).get("education", ""),
        "education_other": (payload or {}).get("education_other", ""),
        "license_years": (payload or {}).get("license_years", ""),
        "vision": (payload or {}).get("vision", ""),
        "color_vision_def": (payload or {}).get("color_vision_def", ""),
    }

    out_path = os.path.join(pdir, "post_study_demographics.csv")
    _v2_write_single_row(out_path, row)

def design_params_to_overlay_colors(dp, visible_categories, bounds):
    """
    dp contains:
      alpha_* in [0.1, 1]
      t_* in [0,1]
    """
    a_vehicles_u8 = int(round(float(dp.get("alpha_vehicles", 1.0)) * 255))
    a_people_u8 = int(round(float(dp.get("alpha_people", 1.0)) * 255))
    a_signs_u8 = int(round(float(dp.get("alpha_traffic_signs", 1.0)) * 255))

    t_v = clamp01(float(dp.get("t_vehicles", dp.get("hue_vehicles", 0.5))))
    t_p = clamp01(float(dp.get("t_people", dp.get("hue_people", 0.5))))
    t_t = clamp01(float(dp.get("t_traffic_signs", dp.get("hue_traffic_signs", 0.5))))

    rgb_vehicles, _ = color_from_curves_3anchors("vehicles", t_v, OKLCH_ANCHORS_3)
    rgb_people, _ = color_from_curves_3anchors("people", t_p, OKLCH_ANCHORS_3)
    rgb_signs, _ = color_from_curves_3anchors("traffic_signs", t_t, OKLCH_ANCHORS_3)

    colors_rgba_by_cat = {
        "vehicles": (*rgb_vehicles, a_vehicles_u8),
        "people": (*rgb_people, a_people_u8),
        "traffic_signs": (*rgb_signs, a_signs_u8),
    }

    overlay_colors = []
    for cat in visible_categories:
        rgba = colors_rgba_by_cat.get(cat, (0, 0, 0, 0))
        r, g, b, a = rgba

        r_low, r_high = bounds[cat]["r"]
        g_low, g_high = bounds[cat]["g"]
        b_low, b_high = bounds[cat]["b"]
        a_low, a_high = bounds[cat]["a"]

        r = int(max(r_low, min(r_high, r)))
        g = int(max(g_low, min(g_high, g)))
        b = int(max(b_low, min(b_high, b)))
        a = int(max(a_low, min(a_high, a)))

        overlay_colors.extend([r, g, b, a])

    return overlay_colors
@app.route('/thank_you')
def thank_you():
    update_participant_meta(
        status="finished",
        study_finished_at=_timestamp_iso(),
        post_study_done=True,
        current_setting_id=None,
        current_condition=None,
        completed_settings=list(session.get("settings_order", []) or []),
        lock_active=False,
        participant_lock_token_present=False,
        last_event_at=_timestamp_iso(),
    )
    log_participant_event("study_finished")
    _unlock_current_participant()
    session.pop("participant_lock_token", None)
    return render_template('thank_you.html', participant_id=session.get("participant_id"))


@app.route('/learn_more')
def learn_more():
    # Infoseite, erreichbar über das Menü oben auf der Startseite
    return render_template('learn_more.html')


#######################################################################
###########################   Admin Panel   ###########################
#######################################################################

@app.route('/log_in')
def log_in():
    # Admin Log-in Seite
    return render_template('log_in.html')
@app.route('/login', methods=['POST'])
def login():
    # Prüfen, ob Nutzername und Passwort richtig sind
    # Beim erfolgreichen einloggen wird der username in der Session abgespeichert
    username = request.form['username']
    password = request.form['password']
    print("log in with username:", username, " and password:", password)
    if username in users and users[username] == password:
        session['username'] = username
        return redirect(url_for('admin'))
    else:
        return redirect(url_for('log_in'))

def check_login(f):
    # Hier wird eine Wrapper-Funktion zurückgegeben, die prüft, ob sicher der User in der aktuellen Session bereits erfolgreich als Admin eingeloggt hat
    # Es wurde bereits erfolgreich eingeloggt, wenn der username beim einloggen in der aktuellen Session gespeichert wurde
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            # Username nicht vorhanden -> User nicht eingeloggt -> Weiterleitung auf Log-In Seite
            return redirect(url_for('log_in'))
        return f(*args, **kwargs)
    return decorated_function
@app.route('/admin')
@check_login
def admin():
    # Admin Seite, für Download der Ergebnisse, Upload von Video und Auswahl der verwendeten Videos
    # DEr check_login Wrapper stellt sicher, dass diese Seite nur mit Log-In erreichbar ist. Ist der User noch nicht eingeloggt, wird auf die log_in weitergeleitet
    # Hier wird eine Liste mit allen Videos erstellt, die load_button_states Methode gibt zurück, welche davon ausgewählt sind, bzw. nicht verwendet werden
    video_files = os.listdir(ORIG_VIDEOS_DIRECTORY)
    if ".gitignore" in video_files:
        video_files.remove(".gitignore")
    # Aus der orig_videos_selection.txt Datei lesen, welche Video ausgewählt, bzw. welche nicht verwendet werden
    selected_videos = {}
    if os.path.exists(VIDEO_SELECTION_FILE):
        selected_videos = {}
        skipable, rows = _read_selection_file(VIDEO_SELECTION_FILE)
        for filename, state in rows:
            selected_videos[filename] = state

    # category information aus segmentation_categories.json lesen
    _, combined_categories, visible_categories, categories, bounds = get_category_colors()
    categories_ = categories + [f"{k} ({', '.join(v[:-1]) + ' and ' + v[-1] if len(v) > 1 else v[0]})" for k, v in combined_categories.items()]
    visible_categories_ = [k if k in categories else f"{k} ({', '.join(combined_categories[k][:-1]) + ' and ' + combined_categories[k][-1] if len(combined_categories[k]) > 1 else combined_categories[k][0]})" for k in visible_categories]
    # Optimizer settings auslesen
    opt_settings = {"seed" : 5, "num_initial_samples" : 5, "num_iterations" : 20, "batch_size" : 1, "num_restart" : 10, "raw_samples" : 2048, "mc_samples" : 512}
    with open('static/optimizer_options.json', 'r') as f:
        opt_settings.update(json.load(f))
    # Admim Seite mit Hilfe der geladenen Infos öffnen
    return render_template('admin.html', video_files = video_files, selected_videos = selected_videos, categories = categories_, visible_categories = visible_categories_, opt_settings = opt_settings, bounds = bounds, skipable = skipable)

@app.route('/admin/upload', methods=['POST'])
@check_login
def upload_file():
    # Video Datei wird hochgeladen, hier werden alle möglichen Fehler abgefangen
    # Nur im dritten if Statement ist alles richtig und die save_file Methode wird aufgerufen
    print("file is being uploaded")
    if 'file' not in request.files:
        print("error uploading")
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        print("incorrect file name")
        return redirect(request.url)
    if file and '.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in {'mp4'}:
         # Erfolgreicher Upload -> Datei wird gepseichert
        save_video_file(file)
        return redirect(url_for('admin'))
    else:
        print("file extension not allowed")
        return redirect(request.url)
def save_video_file(file):
    # Die Datei wird in einer Zwischenablage gespeichert, solange die Erkennungmodelle drüber laufen und ihre Ergebnisse speichern.
    # Die Ergebnisse der Modelle werden abgespeichert, so dass während dem Prozess relativ schnell die Video Overlays gemacht werden können
    # Wenn die Modelle fertig sind, wird das unveränderte Video in den orig_videos Ordner verschoben und ist absofort für alle Nutzer verfügbar
    # Es wird außerdem in der orig_videos_selection.txt vermerkt, dass das neue Video verfügbar ist
    # Damit keine 2 Video den gleichen Name haben wird hier erstmal geprüft welche Name es schon gibt und notfalls mit Zahlen hinter dem Dateiname hochgezählt, bis es den Name noch nicht gibt
    filename = file.filename
    filepath = os.path.join(ORIG_VIDEOS_DIRECTORY, filename)
    if os.path.exists(filepath):
        filename_without_ext, file_extension = os.path.splitext(filename)
        counter = 1
        while os.path.exists(os.path.join(ORIG_VIDEOS_DIRECTORY, f"{filename_without_ext}_{counter}{file_extension}")):
            counter += 1
        filename = f"{filename_without_ext}_{counter}{file_extension}"
    # Ist der Dateiname gefunden, wird das Video in die Zwischenablage für die Verarbeitung der Erkennungsmodelle gelegt
    file.save(os.path.join(VIDEO_PROCESSING_DIRECTORY, filename))
    # In einem neuen Prozess wird die Verarbeitung des Videos gestartet, dass die Ergebnisse speichert. Das Video landet nach der Verarbeitung in dem orig_video Ordner
    # Für die Segmentation wird in das conda encironment mit ikomia installation gewechselt (daher auch der neue Prozess anstatt einfach nur ein neuer Thread)
    # Die Datei video_segmentation.py bekommt beim Ausführen über die Konsole alle nötigen Pfade übergeben
    command = f"conda activate {SEGMENTATION_ENV} && python video_segmentation.py {filename} {VIDEO_PROCESSING_DIRECTORY} {ORIG_VIDEOS_DIRECTORY} {VIDEO_SELECTION_FILE} {SEGMENTATION_DIRECTORY}"
    subprocess.Popen(command, shell=True)
    return filename

@app.route('/admin/update_video_selection', methods=['POST'])
def update_video_selection():
    # Diese Funktion wird aufgerufen, wenn im Admin Panel unter der Videoauswahl auf den Speicherknopf gedrückt wird
    # Es wird dann in der orig_videos_selection.txt Datei die ausgewählten Videos und deren Reihenfolge angepasst
    print("changed video selection")
    form_data = request.form
    # read current file
    with open(VIDEO_SELECTION_FILE, 'r') as file:
        lines = file.readlines()
    # option über skipable oder nicht skipable aus der bisherigen Datei übernehmen
    skipable_line = lines[0].strip()
    # for each video collect wether it is selected and the order
    video_entries = []
    for key, value in form_data.items():
        video_file = key.replace('order_', '')
        video_entries.append(f"{video_file}:{value}")
    # store new file
    with open(VIDEO_SELECTION_FILE, 'w') as file:
        file.write(f"{skipable_line}"+"\n")
        file.write("\n".join(video_entries)+"\n")
    return jsonify({'status': 'success'})

@app.route('/admin/save_skipable', methods=['POST'])
def save_skipable():
    # Diese Funktion wird aufgerufen, wenn im Admin Panel unter der Videoauswahl auf den Speicherknopf gedrückt wird
    # Es wird dann in der ersten Zeile der orig_videos_selection.txt Datei angepasst
    data = request.json
    print(data)
    skipable = data.get('skipable', 'False') == 'True'
    # Lesen der aktuellen Datei
    with open(VIDEO_SELECTION_FILE, 'r') as file:
        lines = [l.strip() for l in file.readlines()]
    lines[0] = 'skipable' if skipable else 'nicht skipable'
    # Datei mit Änderung in erster Zeile speichern    
    with open(VIDEO_SELECTION_FILE, 'w') as file:
        file.write("\n".join(lines)+"\n")
    return jsonify({'status': 'success', 'skipable': skipable})

@app.route('/admin/save_categories', methods=['POST'])
def save_categories():
    # Diese Funktion wird aufgerufen, wenn im Admin Panel unter der Kategorienauswahl auf den Speicherknopf gedrückt wird
    # Es wird dann in der segmentation_categories.json Datei die visible_categories angepasst
    print("changed visible categories")
    data = request.json
    # im Admin Panel ausgewählte Kategorien 
    new_categories = {item.split(' (')[0] : {"r":[0,255],"g":[0,255],"b":[0,255],"a":[75,200],"a_cut":100} for item in data['categories']}
    # bisherige Einstellungen
    with open('static/segmentation_categories.json', 'r') as f:
        segmentation_categories = json.load(f)
    visible_categories = segmentation_categories.get('visible_categories', {})
    # Adjust current category selection to new selection from Admin panel
    updated_categories = {}
    for category, default_values in new_categories.items():
        updated_categories[category] = visible_categories[category] if category in visible_categories else default_values
    segmentation_categories['visible_categories'] = updated_categories
    # neue Datei speichern
    with open('static/segmentation_categories.json', 'w') as f:
        json.dump(segmentation_categories, f, indent=4, separators=(',', ': '), sort_keys=True)
    return jsonify({"status": "OK"})

@app.route('/admin/save_bounds', methods=['POST'])
def save_bounds():
    # Diese Funktion wird aufgerufen, wenn im Admin Panel unter den Bound Settings auf den Speicherknopf gedrückt wird
    # Es wird dann in der segmentation_categories.json Datei angepasst
    print("changed category bound settings")
    new_bounds = request.json
    print(new_bounds)
    # bisherige Einstellungen anpassen
    with open('static/segmentation_categories.json', 'r') as f:
        segmentation_categories = json.load(f)
        for key in new_bounds.keys():
            stripped_key = key.split(' (')[0]
            if stripped_key in segmentation_categories['visible_categories']:
                segmentation_categories['visible_categories'][stripped_key] = new_bounds[key]
    # neue Datei speichern
    with open('static/segmentation_categories.json', 'w') as f:
        json.dump(segmentation_categories, f, indent=4, separators=(',', ': '), sort_keys=True)
    return jsonify({"status": "OK"})

@app.route('/admin/save_optimizer_settings', methods=['POST'])
def save_optimizer_settings():
    # Diese Funktion wird aufgerufen, wenn im Admin Panel unter den Optimizer Settings auf den Speicherknopf gedrückt wird
    # Es wird dann in der optimizer_options.json Datei angepasst
    print("changed optimizer settings")
    new_settings = request.json
    with open('static/optimizer_options.json', 'w') as f:
        json.dump(new_settings, f, indent=4, separators=(',', ': '))
    return jsonify({"status": "success"})


@app.get("/pre_study")
def pre_study():
    # If someone opens this without a started session, send to index
    if "participant_id" not in session:
        return redirect(url_for("index"))

    _touch_current_participant()
    update_participant_meta(
        pre_study_done=bool(session.get("pre_study_done", False)),
        completed_settings=_completed_settings_snapshot(),
    )
    return render_template("pre_study.html")


@app.post("/submit_pre_study")
def submit_pre_study():
    if "participant_id" not in session:
        return jsonify({"status": "error", "message": "no active session"}), 400

    _touch_current_participant()

    # We expect JSON from the browser
    payload = request.get_json(silent=True) or {}

    # Save to v2 structure
    try:
        v2_save_pre_study(payload)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

    # Mark done, then continue to setting flow
    session["pre_study_done"] = True
    update_participant_meta(
        pre_study_done=True,
        completed_settings=_completed_settings_snapshot(),
    )
    log_participant_event("pre_study_submitted")
    return jsonify({"status": "ok", "next": url_for("instruction_current_setting")})


@app.get("/post_setting")
def post_setting():
    if "participant_id" not in session:
        return redirect(url_for("index"))

    _touch_current_participant()
    update_participant_meta(
        current_setting_id=session.get("setting_id"),
        current_condition=session.get("condition_label"),
        completed_settings=_completed_settings_snapshot(),
    )

    if not session.get("post_setting_required", False):
        return redirect(url_for("instruction_current_setting"))

    return render_template(
        "post_setting_study.html",
        setting_id=session.get("setting_id", "NA"),
        condition=session.get("condition_label", "NA"),
    )


@app.post("/submit_post_setting")
def submit_post_setting():
    if "participant_id" not in session:
        return jsonify({"status": "error", "message": "no active session"}), 400

    _touch_current_participant()

    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()

    try:
        v2_save_post_setting(payload or {})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

    completed_setting_id = session.get("setting_id")
    completed_condition = session.get("condition_label")
    session["post_setting_required"] = False

    settings_order = session.get("settings_order", [])
    idx = int(session.get("settings_idx", 0))
    if idx < len(settings_order):
        session["settings_idx"] = idx + 1

    next_setting_id = None
    next_condition = None
    if int(session.get("settings_idx", 0)) < len(settings_order):
        next_setting_id = settings_order[int(session.get("settings_idx", 0))]
        next_cfg = SETTINGS.get(next_setting_id, {})
        next_condition = next_cfg.get("condition")

    update_participant_meta(
        current_setting_id=next_setting_id,
        current_condition=next_condition,
        completed_settings=_completed_settings_snapshot(),
    )
    log_participant_event(
        "post_setting_submitted",
        setting_id=completed_setting_id,
        condition=completed_condition,
        next_setting_id=next_setting_id,
        next_condition=next_condition,
    )

    if int(session.get("settings_idx", 0)) >= len(settings_order):
        return jsonify({"status": "ok", "next": url_for("post_study")})

    return jsonify({"status": "ok", "next": url_for("instruction_current_setting")})


@app.get("/instruction_current_setting")
def instruction_current_setting():
    if "participant_id" not in session:
        return redirect(url_for("index"))

    _touch_current_participant()

    if not session.get("pre_study_done", False):
        return redirect(url_for("pre_study"))

    settings_order = session.get("settings_order", [])
    idx = session.get("settings_idx", 0)

    if idx >= len(settings_order):
        return redirect(url_for("post_study")) # later: post-study page

    setting_id = settings_order[idx]
    cfg = SETTINGS[setting_id]
    mode = cfg["mode"]  # "static" or "mobo"

    if mode == "mobo":
        return render_template("instructions_mobo.html", setting_id=setting_id)
    return render_template("instructions_static.html", setting_id=setting_id)





if __name__ == '__main__':
    
    ## Create the neccesary folder structure (if not allready exsisting)
    folders = ['static','static/videos_in_processing','static/video_segmentation','static/videos','static/orig_videos','static/results/','static/results_v2']
    os.makedirs(STATIC_PRECOLORED_DIRECTORY, exist_ok=True)
    for m in MODELS:
        for base in (VIDEO_DIRECTORY, SEGMENTATION_DIRECTORY):
            os.makedirs(os.path.join(base, m), exist_ok=True)
    for folder in folders:
        if not os.path.exists(folder):
            print(f"Warning: The folder {folder} was not found and created new.")
            os.makedirs(folder, exist_ok=True)
    ## Raise an Error if a file needed to run the project is missing
    needed_files = ['static/segmentation_categories.json','static/optimizer_options.json','static/hintergrundbild.png',
    'video_segmentation.py','video_coloring.py','optimizer.py','templates/pre_study.html','templates/instructions_static.html','templates/instructions_mobo.html','static/sample_imagre_instructions.png','templates/post_setting_study.html','templates/post_study_and_demographics.html',
    'templates/admin.html','templates/learn_more.html','templates/log_in.html','templates/participant_already_active.html','templates/rating.html','templates/start_page.html','templates/thank_you.html','templates/video_not_skipable.html','templates/video_skipable.html','static/video_segmentation/A/morning_video_01.json','static/video_segmentation/B/morning_video_01.json']
    for file in needed_files:
        if not os.path.exists(file):
            raise FileNotFoundError(f"Required file '{file}' not found. The project is not able to run. Please check the Read me for information on this file.")
    ## create results.csv file with headers if backwards compatibility is explicitly enabled
    if ENABLE_LEGACY_RESULTS_CSV:
        results_file = 'static/results/results.csv'
        if not os.path.exists(results_file) or os.path.getsize(results_file) == 0:
            print("Warning: The results.csv file did not exsist or was empty (More info in the file in the Read Me). It was created from scratch and now only contains the column headers. The programm will continue storing the results as expected.")
            with open(results_file, 'w') as f:
                f.write("internal_user_id,user_id,model,video,iteration,result_trust,result_understanding,result_mentalload,result_safety,result_aesthetics,result_acceptance,seed,num_initial_samples,num_iterations,batch_size,num_restart,raw_samples,mc_samples,timestamp\n")
    ## Write the video selection file if it doesn't exsist
    selection_file = 'static/orig_videos_selection.txt'
    if not os.path.exists(selection_file) or os.path.getsize(selection_file) == 0:
        print("Warning: The orig_videos_selection.txt file did not exsist or was empty (More info in the file in the Read Me). It was created from scratch. The playback mode for videos was set to skipable and all available video were selected to be part of the study. Both can be changed in the Admin Panel.")
        video_files = [f for f in os.listdir('static/orig_videos') if f.endswith('.mp4')]    
        with open(selection_file, 'w') as f:
            f.write("skipable\n")  # Write the header
            for idx, video in enumerate(video_files, start=1):
                f.write(f"{video}:{idx}"+"\n")
    ## Warning if the video folder is empty
    if not any(file.endswith('.mp4') for file in os.listdir('static/orig_videos')):
        print("Warning: There are currently no videos uploaded. Participation in the study is therefore not possible yet. Please first upload a video in the Admin panel. Maro info is in the Read Me")
    
    # Stürtz der Server ab, whrend gerade ein User ein Video angeschaut hat, ist diesses immernoch gespeichert.
    # Damit der Video Ordner nicht überfüllt wird, werden hier alle Dateien, die älter als 30 min sind gelöscht.
    files = (os.path.join("static/videos", f) for f in os.listdir("static/videos"))
    for f in files:
        if os.path.isfile(f) and time.time() - os.path.getmtime(f) > 30*60:
            os.remove(f)


    # Flask App laufen lassen, damit wird der Web Server gestartet
    # Einstellungen dazu gibt's am Anfang des Codes beim erstellen der Flask App
    app.run(debug=False)
