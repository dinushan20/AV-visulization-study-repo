from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import os
import time
import subprocess
import json
import csv
from uuid import uuid4
from functools import wraps
from datetime import datetime
import colorsys
import random
import hashlib




# --- Video coloring performance knobs ---
# If True and CUDA is available, mask-based overlays are blended on GPU (PyTorch),
# and (optionally) encoded with NVENC via ffmpeg for speed.
USE_CUDA_OVERLAY = True
CUDA_BATCH_SIZE = 32
USE_NVENC = True
# ---------------------------------------

MODELS = ["A","B","C"]
MODEL_LABELS = {"A": "High", "B": "Mid", "C": "Low"}
TRIALS_PER_SESSION = 12

SETTINGS = {
    "S1": {"reliability": "R_high", "mode": "static", "model": "A"},
    "S2": {"reliability": "R_mid",  "mode": "static", "model": "B"},
    "S3": {"reliability": "R_low",  "mode": "static", "model": "C"},
    "S4": {"reliability": "R_high", "mode": "mobo",   "model": "A"},
    "S5": {"reliability": "R_mid",  "mode": "mobo",   "model": "B"},
    "S6": {"reliability": "R_low",  "mode": "mobo",   "model": "C"},
}

STATIC_PRECOLORED_DIRECTORY = "static/static_precolored/"

RELIABILITY_VALUES = {
    # by reliability label
    "R_high": 0.864,
    "R_mid":  0.774,
    "R_low":  0.653,
    # by model label (for /start/A debugging)
    "A": 0.864,
    "B": 0.774,
    "C": 0.653,
}


STATIC_VISIBLE_CATEGORIES = ["vehicles", "people", "traffic_signs"]

# Flattened as [r,g,b,a, r,g,b,a, r,g,b,a] matching STATIC_VISIBLE_CATEGORIES order
STATIC_OVERLAY_COLORS = [
    60,  20, 220, 140.5,   # vehicles
    142,  0,   0, 140.5,   # people
    230, 230,  0, 140.5,   # traffic_signs
]


# 3×3 Latin square fully balanced (6 rows). Repeat for 18 participants.
LATIN6 = {
    1: ["S1","S2","S6","S3","S5","S4"],
    2: ["S2","S3","S1","S4","S6","S5"],
    3: ["S3","S4","S2","S5","S1","S6"],
    4: ["S4","S5","S3","S6","S2","S1"],
    5: ["S5","S6","S4","S1","S3","S2"],
    6: ["S6","S1","S5","S2","S4","S3"],
}



def get_model_order_for_participant(pid_int: int):
    """Return a 3-length order for the given participant number (1..N)."""
    row = (pid_int - 1) % 6
    return LATIN6[row]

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



# import all needed functions for video processing and coloring
from video_coloring import get_category_colors, color_video, preload_segmentation_json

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

# File pths
VIDEO_DIRECTORY = "static/videos/"
ORIG_VIDEOS_DIRECTORY = "static/orig_videos/"
VIDEO_PROCESSING_DIRECTORY = "static/videos_in_processing/"
VIDEO_SELECTION_FILE = "static/orig_videos_selection.txt"
RESULTS_FILE = "static/results/results.csv"
SEGMENTATION_DIRECTORY = "static/video_segmentation/"

optimizers = {} # Hier wird für jeden User eine Optimizer gespeichert. Aufbau ist process_user_id: MOBO_Optimizer
users = {'a': 'a'} # Anmeldeoptionen für das Admin Panel

@app.get("/start/<model>")
def start_model(model):
    assert model in MODELS
    create_session(model)
    _ensure_study_state(reset_index=True)
    _init_optimizer_and_first_video()          # <-- add this
    return redirect(url_for("video_page"))


@app.get("/start_participant/<int:pid>")
def start_participant(pid: int):
    """
    Start a study session for a given participant ID.

    We map the participant to one of the 6 Latin-square rows,
    and store the resulting order of settings S1..S6 in the session.
    """

    # Important: avoid leaking state from a previous participant in the same browser
    session.clear()

    # Keep participant id as string for logging
    session["participant_id"] = str(pid)

    # Map pid -> group 1..6
    group = ((pid - 1) % 6) + 1
    settings_order = LATIN6[group]   # e.g. ["S1","S2","S6","S3","S5","S4"]

    session["settings_order"] = settings_order
    session["settings_idx"] = 0      # index into settings_order

    # Jump into the first setting
    return redirect(url_for("start_current_setting"))

def get_model_order_for_participant(pid_int: int):
    """Return the S1..S6 order row for this participant."""
    group = ((pid_int - 1) % 6) + 1  # 1..6
    return LATIN6[group]




@app.get("/start_current_setting")
def start_current_setting():
    """
    Initialize the current setting (S1..S6) for this participant.

    Uses SETTINGS to map Sx -> reliability, mode (static/mobo), and model (A/B/C).
    """
    settings_order = session.get("settings_order")
    if not settings_order:
        # Fallback: if someone hits this directly, send them to start page
        return redirect(url_for("index"))

    idx = session.get("settings_idx", 0)
    if idx >= len(settings_order):
        # All settings done -> thank you page
        return redirect(url_for("thank_you"))

    setting_id = settings_order[idx]
    cfg = SETTINGS[setting_id]

    session["setting_id"] = setting_id
    session["reliability"] = cfg["reliability"]   # e.g. "R_high"
    session["mode"] = cfg["mode"]                 # "static" or "mobo"
    session["model"] = cfg["model"]               # "A"/"B"/"C" as before

    # Prepare per-session counters
    create_session(session["model"])
    _ensure_study_state(reset_index=True)

    # Branch to the correct initialization depending on mode
    if session["mode"] == "mobo":
        _init_mobo_condition()
    else:
        _init_static_condition()

    return redirect(url_for("video_page"))




def create_session(model):
    session.setdefault("participant_id", make_pid())
    session["user_id"] = str(session.get("participant_id", "NA"))
    session["model"] = model
    session["trial_idx"] = 0
    session.setdefault("completed_models", [])



@app.route('/')
def index():
    _, rows = _read_selection_file(VIDEO_SELECTION_FILE)
    videos_available = len(rows) > 0

    # Pre-generate an ID once (so refresh doesn't constantly change it)
    session.setdefault("pre_participant_id", make_pid())

    return render_template(
        'start_page.html',
        videos_available=videos_available,
        participant_id=session["pre_participant_id"]
    )


@app.get("/start_participant_auto")
def start_participant_auto():
    """
    Starts the session with an auto-generated participant ID.
    No manual input.
    """
    pid = session.get("pre_participant_id") or make_pid()

    # avoid leaking state from a previous participant in the same browser
    session.clear()

    session["participant_id"] = pid

    # Deterministic group mapping from the string ID (stable across server restarts)
    h = hashlib.sha256(pid.encode("utf-8")).hexdigest()
    group = (int(h, 16) % 6) + 1  # 1..6

    session["settings_order"] = LATIN6[group]
    session["settings_idx"] = 0
    session["completed_settings"] = []
    session["completed_models"] = []

    return redirect(url_for("start_current_setting"))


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
    opt_settings = {"seed" : 5, "num_initial_samples" : 2, "num_iterations" : 3, "batch_size" : 1, "num_restart" : 10, "raw_samples" : 2048, "mc_samples" : 512}
    opt_settings.update(load_optimizer_options(session.get("model")))
    # Create optimizer
    optimizer = MOBO_Optimizer(
    problem_dim=6,
    num_objs=3,  # calibration, aesthetics, mental_score
    num_initial_samples=opt_settings["num_initial_samples"],
    num_iterations=opt_settings["num_iterations"],
    seed=opt_settings["seed"],
    batch_size=opt_settings["batch_size"],
    num_restart=opt_settings["num_restart"],
    raw_samples=opt_settings["raw_samples"],
    mc_samples=opt_settings["mc_samples"]
    )

    # store optimizer for this setting/session
    optimizers[session["process_user_id"]] = optimizer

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
        segmentation_frames=preload_segmentation_json(model_path(SEGMENTATION_DIRECTORY) + session['videos'][session['current_video_index']].replace('.mp4', '.json')),
        use_cuda=USE_CUDA_OVERLAY,
        batch_size=CUDA_BATCH_SIZE,
        use_nvenc=USE_NVENC,
    )

def _init_mobo_condition():
    """
    Initialization for a MOBO setting (adaptive condition).

    For now this simply wraps the existing optimizer+video initialization logic.
    """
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

    # Start clean (same idea as start_participant does)
    session.clear()

    # Same Latin-square logic you already use in start_participant()
    group = ((pid - 1) % 6) + 1
    session["participant_id"] = pid
    session["settings_order"] = LATIN6[group]
    session["settings_idx"] = 0
    session["completed_settings"] = []
    session["completed_models"] = []

    # Same setup you already do in start_current_setting()
    setting_id = session["settings_order"][session["settings_idx"]]
    setting = SETTINGS[setting_id]

    create_session(setting["model"])
    session["current_setting"] = setting_id
    session["mode"] = setting["mode"]
    session["reliability"] = setting["reliability"]

    _ensure_study_state(reset_index=True)

    if session["mode"] == "mobo":
        _init_mobo_condition()
    else:
        _init_static_condition()

    return jsonify({"status": "ok"})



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

def suggestion6_to_overlay_colors(suggestion, visible_categories, bounds):
    """
    suggestion order: [a_v, a_p, a_t, h_v, h_p, h_t] each in [0,1]
    Returns overlay_colors in the old format:
    [r,g,b,a, r,g,b,a, r,g,b,a] aligned with visible_categories order.
    """
    a_v, a_p, a_t, h_v, h_p, h_t = map(_as_float, suggestion)

    # alpha in [0.1, 1.0] -> [26, 255]
    def alpha255(t):
        alpha = 0.1 + t * 0.9
        return int(round(alpha * 255))

    # hue ranges
    hue_vehicles = 232.0 + h_v * 40.0              # [232, 272]
    hue_people   = (340.0 + h_p * 40.0) % 360.0    # [340, 20] wrap
    hue_signs    = 40.0  + h_t * 40.0              # [40, 80]

    rv, gv, bv = hsl_hue_to_rgb255(hue_vehicles)
    rp, gp, bp = hsl_hue_to_rgb255(hue_people)
    rs, gs, bs = hsl_hue_to_rgb255(hue_signs)

    group_rgba = {
        "vehicles":       (rv, gv, bv, alpha255(a_v)),
        "people":         (rp, gp, bp, alpha255(a_p)),
        "traffic_signs":  (rs, gs, bs, alpha255(a_t)),
    }

    overlay = []
    for cat in visible_categories:
        key = str(cat).strip().lower()

        # If your visible categories are exactly the 3 groups, this is direct.
        # If not, you can map sub-names into one group here.
        if "traffic" in key or "sign" in key or "light" in key or "pole" in key:
            grp = "traffic_signs"
        elif "people" in key or "person" in key or "rider" in key or "bicycle" in key or "motorcycle" in key:
            grp = "people"
        else:
            grp = "vehicles"

        r, g, b, a = group_rgba[grp]

        # clamp to bounds (important if your JSON has tighter ranges)
        if bounds and cat in bounds:
            r = max(bounds[cat]["r"][0], min(bounds[cat]["r"][1], r))
            g = max(bounds[cat]["g"][0], min(bounds[cat]["g"][1], g))
            b = max(bounds[cat]["b"][0], min(bounds[cat]["b"][1], b))
            a = max(bounds[cat]["a"][0], min(bounds[cat]["a"][1], a))

        overlay.extend([int(r), int(g), int(b), int(a)])

    return overlay


def suggestion6_to_design_params(suggestion) -> dict:
    a_v, a_p, a_t, h_v, h_p, h_t = map(_as_float, suggestion)

    alpha_vehicles = 0.1 + a_v * 0.9
    alpha_people = 0.1 + a_p * 0.9
    alpha_traffic_signs = 0.1 + a_t * 0.9

    hue_vehicles = 232.0 + h_v * 40.0
    hue_people = (340.0 + h_p * 40.0) % 360.0
    hue_traffic_signs = 40.0 + h_t * 40.0

    return {
        "alpha_vehicles": round(alpha_vehicles, 4),
        "alpha_people": round(alpha_people, 4),
        "alpha_traffic_signs": round(alpha_traffic_signs, 4),
        "hue_vehicles": round(hue_vehicles, 2),
        "hue_people": round(hue_people, 2),
        "hue_traffic_signs": round(hue_traffic_signs, 2),
    }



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


@app.route('/video')
def video_page():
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
        video_file_name=video_file_name
    )



@app.route('/rating')
def rating_page():
    # Auf dieser Seite kann der Nutzer über Slider seine Bewertung abgeben.
    # Die Bewertung wird unter seiner process_user_id abgespeichert
    os.path.exists(os.path.join(os.getcwd(), 'new_folder', 'file.txt'))
    return render_template('rating.html', process_user_id=session['process_user_id'], skipable=session['video_skipable'])
@app.route('/return_to_video', methods=['POST'])
def return_to_video():
    # Bevor es zum Video zurückgeht wird der aktuelle Zustand beim Fragebogen zwischengespeichert
    ratings = request.form.to_dict()
    session['ratings'] = ratings
    return 'Ratings saved'

@app.route('/process_sliders', methods=['POST'])
def process_sliders():
    sr = request.json  # NOW: [trust_slider, mentalload_raw, aesthetik]

    # values exact order from rating.html
    trust_slider = float(sr[0])        # 0..100
    mentalload_raw = float(sr[1])      # 1..20
    aesthetik = float(sr[2])           # 0..6
    # --- 3 OBJECTIVES (higher is better) ---
    trust_norm = trust_slider / 100.0
    mental_norm = (mentalload_raw - 1.0) / 19.0   # 0..1
    mental_score = 1.0 - mental_norm              # 1..0
    aesthetic_score = aesthetik / 6.0             # 0..1

    reliability_key = session.get("reliability") or session.get("model")
    reliability_key = session.get("reliability")
    if reliability_key not in RELIABILITY_VALUES:
        raise RuntimeError(f"Missing/invalid reliability label in session: {reliability_key}")
    R = RELIABILITY_VALUES[reliability_key]
    calibration_score=-abs(trust_norm-R)
    values = [calibration_score, aesthetic_score, mental_score]

    #  store raw answers + derived objectives in session 
    session["q_trust_slider"] = trust_slider
    session["q_mentalload_raw"] = mentalload_raw
    session["q_aesthetics_raw"] = aesthetik
    session["trust_norm"] = trust_norm
    session["reliability_R"] = R
    session["calibration_error_abs"] = abs(trust_norm - R)  
    session["obj_calibration"] = calibration_score
    session["obj_aesthetics"] = aesthetic_score
    session["obj_mental_score"] = mental_score
    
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

    

STATIC_TRIALS_PER_SETTING = 5  # number of trials per STATIC setting


def _handle_static_step(values, values_unnormalized):
    session['static_trial_idx'] = session.get('static_trial_idx', 0) + 1

    # log results
    store_results(values_unnormalized, is_static=True)

    # early end logic (optional) - keep if you want:
    if min(values) == 1 and session.get('early_end'):
        return _finish_setting_and_maybe_advance()
    elif min(values) == 1:
        session['early_end'] = True
        return jsonify({'message': 'Values received and processed successfully'})

    session['early_end'] = False

    # end after N static trials
    if session['static_trial_idx'] >= STATIC_TRIALS_PER_SETTING:
        return _finish_setting_and_maybe_advance()

    # continue: nothing to render, video stays the same precolored file
    return jsonify({'message': 'Values received and processed successfully'})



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

    

    opt = optimizers[session['process_user_id']]

    # Log first (this matches the video just watched)
    store_results(values_unnormalized, is_static=False)

    try:
        suggestion = opt.get_parameter_suggestion(values)   # call ONCE
    except Exception as e:
        if "no more suggestion" in str(e).lower():
            return _finish_setting_and_maybe_advance()
        raise

    session["design_params"] = suggestion6_to_design_params(suggestion)

    session["overlay_colors"] = suggestion6_to_overlay_colors(
        suggestion,
        session["visible_categories"],
        session["bounds"]
    )
    # Normal MOBO step
    session['early_end'] = False
    print("Received slider values for user", session['process_user_id'], ":", values)





    # Create new colored video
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
        segmentation_frames=preload_segmentation_json(model_path(SEGMENTATION_DIRECTORY) + session['videos'][session['current_video_index']].replace('.mp4', '.json')),
        use_cuda=USE_CUDA_OVERLAY,
        batch_size=CUDA_BATCH_SIZE,
        use_nvenc=USE_NVENC,
    )
    time.sleep(1)
    return jsonify({'message': 'Values received and processed successfully'})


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

    # 2) Advance to next setting
    settings_order = session.get("settings_order", [])
    idx = session.get("settings_idx", 0) + 1
    session["settings_idx"] = idx

    if idx < len(settings_order):
        # Initialize the next setting (this sets up new process_user_id, overlay, etc.)
        _ = start_current_setting()  # we ignore the redirect response here
        # Frontend will just go back to /video
        return jsonify({'message': 'Values received and processed successfully'})
    else:
        # All settings finished for this participant
        return jsonify({'message': 'Session finished'})


def store_results(values_unused, is_static: bool = False):
    """
    Store one trial into RESULTS_FILE.

    We log:
    - identifiers (condition, reliability, mode, model, video, ids, timestamps, setting)
    - raw answers (3)
    - explicit objectives (3) + calibration gap
    - overlay parameters (same as before)
    """
    process_id = session["process_user_id"]
    user_id = session.get("user_id", "NA")
    setting_id = session.get("setting_id", "NA")
    reliability = session.get("reliability", "NA")
    mode = session.get("mode", "mobo")
    model = session.get("model", "NA")

    mode_label = "MOBO" if mode == "mobo" else "Static"
    condition = f"{reliability}-{mode_label}"

    # Iteration (MOBO uses optimizer iteration; STATIC uses static_trial_idx)
    opt = optimizers.get(process_id)
    if (not is_static) and (opt is not None):
        iteration = opt.current_iteration
    else:
        iteration = session.get("static_trial_idx", 0)

    
    data = {
        # identifiers
        "condition": condition,
        #"reliability": reliability,
        #"mode": mode,
        "setting_id": setting_id,


        "user_id": user_id,
        "internal_user_id": process_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "iteration": iteration,

        # raw answered questions (3)
        "q_trust_slider": session.get("q_trust_slider", "Null"),
        "q_mentalload_raw": session.get("q_mentalload_raw", "Null"),
        "q_aesthetics_raw": session.get("q_aesthetics_raw", "Null"),

        # explicit objective-related fields
        "trust_norm": session.get("trust_norm", "Null"),
        "reliability_R": session.get("reliability_R", "Null"),
        #"calibration_error_abs": session.get("calibration_error_abs", "Null"),

        "obj_calibration": session.get("obj_calibration", "Null"),
        "obj_aesthetics": session.get("obj_aesthetics", "Null"),
        "obj_mental_score": session.get("obj_mental_score", "Null"),
    }

   
    if (not is_static) and (opt is not None):
        for k, v in opt.options_dict.items():
            data[k] = v

    # Log the 6 design parameters (the only actual optimization inputs now)
    dp = session.get("design_params", {})
    data.update({
        "alpha_vehicles": dp.get("alpha_vehicles", ""),
        "alpha_people": dp.get("alpha_people", ""),
        "alpha_traffic_signs": dp.get("alpha_traffic_signs", ""),
        "hue_vehicles": dp.get("hue_vehicles", ""),
        "hue_people": dp.get("hue_people", ""),
        "hue_traffic_signs": dp.get("hue_traffic_signs", ""),
    })


    visible = session.get("visible_categories", [])
    overlay = session.get("overlay_colors", [])

    for i, category in enumerate(visible):
        safe_name = category.translate(str.maketrans(" -.:,;#'+*/|\\(){}[]=!?", "_" * 22))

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


    # ---------------- write CSV (drop old columns safely) ----------------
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
            extrasaction="ignore",  # IMPORTANT: allows old rows with old columns
        )
        writer.writeheader()
        if all_data:
            writer.writerows(all_data)
        writer.writerow(data)




@app.route('/thank_you')
def thank_you():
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
    opt_settings = {"seed" : 5, "num_initial_samples" : 5, "num_iterations" : 10, "batch_size" : 1, "num_restart" : 10, "raw_samples" : 2048, "mc_samples" : 512}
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






if __name__ == '__main__':
    
    ## Create the neccesary folder structure (if not allready exsisting)
    folders = ['static','static/videos_in_processing','static/video_segmentation','static/videos','static/orig_videos','static/results/']
    os.makedirs(STATIC_PRECOLORED_DIRECTORY, exist_ok=True)
    for m in MODELS:
        for base in (VIDEO_DIRECTORY, SEGMENTATION_DIRECTORY):
            os.makedirs(os.path.join(base, m), exist_ok=True)
    for folder in folders:
        if not os.path.exists(folder):
            print(f"Warning: The folder \{folder} was not found and created new.")
            os.makedirs(folder, exist_ok=True)
    ## Raise an Error if a file needed to run the project is missing
    needed_files = ['static/segmentation_categories.json','static/optimizer_options.json','static/hintergrundbild.png',
    'video_segmentation.py','video_coloring.py','optimizer.py',
    'templates/admin.html','templates/learn_more.html','templates/log_in.html','templates/rating.html','templates/start_page.html','templates/thank_you.html','templates/video_not_skipable.html','templates/video_skipable.html']
    for file in needed_files:
        if not os.path.exists(file):
            raise FileNotFoundError(f"Required file '{file}' not found. The project is not able to run. Please check the Read me for information on this file.")
    ## create results.csv file with headers if it doesn't allready exsist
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