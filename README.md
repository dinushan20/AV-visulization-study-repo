# Trust Calibration HiTL MOBO

Source-code archive for the Trust Calibration study platform used to evaluate adaptive augmented-visualization feedback for automated driving videos.

This project combines:

- a Flask-based study web application,
- semantic-segmentation-driven video overlays,
- static and adaptive study conditions,
- participant/session management,
- and human-in-the-loop multi-objective Bayesian optimization (MOBO).

The repository is intended as a maintainable source archive for lab use. It documents the code and workflow, while large runtime assets such as model checkpoints, segmentation outputs, videos, and generated study data can be restored from lab storage as needed.

## 1. Project Summary

The application presents participants with segmented driving videos and asks them to rate each visualization. Based on those responses, the system either:

- shows a fixed baseline visualization (`static` conditions), or
- adapts the visualization online with MOBO (`mobo` conditions).

The current implementation optimizes a 6-dimensional design space over three grouped road-user categories:

- `vehicles`
- `people`
- `traffic_signs`

Participants provide three ratings per trial:

- trust in the automated vehicle,
- perceived mental demand,
- aesthetics of the visualization.

These ratings are transformed into three optimization objectives:

- trust-calibration error, minimized,
- mental demand, minimized,
- aesthetics score, maximized.

The study flow supports four within-subject conditions and uses a Latin-square counterbalancing scheme.

## 2. Study Design Implemented in the Code

The application defines four settings in `main.py`:

| Setting | Reliability label | Mode | Model | Condition label |
| --- | --- | --- | --- | --- |
| `S1` | `R_high` | `static` | `A` | `High_Static` |
| `S2` | `R_competitor` | `static` | `B` | `Competitor_Static` |
| `S3` | `R_high` | `mobo` | `A` | `High_MOBO` |
| `S4` | `R_competitor` | `mobo` | `B` | `Competitor_MOBO` |

### Reliability values used for trust calibration

- `R_high = 0.864`
- `R_competitor = 0.842`

The trust response is normalized to `[0, 1]` and compared against the condition-specific reliability to compute a calibration-error objective:

```text
trust_calibration_error =
    ((trust_norm - reliability) ** 2)
    / max(reliability ** 2, (1 - reliability) ** 2)
```

This means the optimizer is not maximizing trust blindly. It minimizes disagreement between participant trust and the target reliability level of the visualization/model condition. Internally, the BO layer converts this smaller-is-better objective into the maximization convention used by BoTorch.

### Counterbalancing

Participants are assigned to one of four Latin-square orders based on participant ID:

- Group 1: `S1 -> S2 -> S4 -> S3`
- Group 2: `S2 -> S3 -> S1 -> S4`
- Group 3: `S3 -> S4 -> S2 -> S1`
- Group 4: `S4 -> S1 -> S3 -> S2`

### Static versus adaptive conditions

- `static` conditions replay pre-rendered videos and do not run the optimizer online.
- `mobo` conditions render a new overlay after each rating using the current optimizer suggestion.

At the end of a MOBO condition, the code selects a best-compromise design from the logged observations and replays that design once more before the condition finishes.

## 3. What Is and Is Not Archived Here

This repository should be treated as the canonical source-code archive, not as a full binary artifact archive.

### Included in the source archive

- Flask application and routes
- MOBO implementation and final-design selection logic
- HTML templates and UI assets
- configuration JSON files that define optimizer settings and category bounds
- helper scripts for segmentation preprocessing, static-render generation, and result export
- reference environment definitions in `Optimizer/` and `Segmentation/`

### Typically not included in the source archive

- model checkpoints in `models/`
- local model/framework clones such as `VLTSeg/` and `mmsegmentation/`
- original study videos in `static/orig_videos/`
- segmentation JSON or memory-mapped mask files in `static/video_segmentation/`
- generated participant videos in `static/videos/`
- generated study results in `static/results/` and `static/results_v2/`
- local virtual environments such as `web_optimizer_env/`

For a fresh checkout from the lab archive, you should assume that code is present but large runtime assets may need to be restored from separate storage.

## 4. High-Level Runtime Flow

1. The admin prepares videos and segmentation assets.
2. A participant starts the study with a numeric participant ID.
3. The participant is assigned a Latin-square condition order.
4. The participant completes a pre-study questionnaire.
5. For each setting:
   - static mode serves a pre-rendered baseline video, or
   - MOBO mode initializes the optimizer, renders an overlay, and serves a participant-specific video.
6. After each video, the participant rates trust, mental demand, and aesthetics.
7. In MOBO mode, the optimizer updates its posterior and proposes the next 6 design parameters.
8. After a setting ends, the participant completes a post-setting questionnaire.
9. After all four settings, the participant completes the final post-study and demographics questionnaire.
10. Logs are written into per-participant folders under `static/results_v2/`.

## 5. Repository Structure

The files below are the most important entry points and maintenance targets.

### Core application

- `main.py`
  - Main Flask application.
  - Defines study flow, session state, participant locking, admin routes, logging, and runtime bootstrap checks.
- `serve.py`
  - Runs the same Flask app with Waitress on `0.0.0.0:8000`.

### Optimization and selection

- `optimizer.py`
  - Contains the MOBO implementation used by the web app.
  - Uses BoTorch and GPyTorch.
  - Logs optimizer observations, hypervolume, state, and final design.
- `final_design_selector.py`
  - Selects the best compromise design after the base MOBO trials.
  - Uses utopia distance, maximin, and aggression-based tie-breaking.
- `study_io.py`
  - Thread-safe helpers for CSV, JSON, and JSONL writing.

### Video and segmentation pipeline

- `video_coloring.py`
  - Renders overlays on top of original videos.
  - Supports polygon-based and mask-based segmentation inputs.
  - Can optionally use CUDA-assisted blending and ffmpeg/NVENC acceleration.
- `video_segmentation.py`
  - CLI entry point that segments a video frame by frame and writes JSON masks.
  - Stores outputs in model-specific subfolders (`A/` and `B/`).
- `custom_seg_tasks.py`
  - Loads the configured segmentation backends and checkpoints for the `high` and `competitor` tiers.

### Preprocessing and utility scripts

- `preprocess_segmentation_masks.py`
  - Converts large segmentation JSON files into `.mask_u8.npy` memory-mapped arrays for much faster runtime loading.
- `make_static_videos.py`
- `make_static_videos_mobo_mid.py`
- `make_static_videos_mobo_mid_npy.py`
  - Utilities for generating pre-rendered static condition videos.
- `render_one_config.py`
  - Renders a single frame/image for a given configuration, useful during design iteration and debugging.
- `export_participants_overview.py`
  - Aggregates `study_meta.json` files into a compact participant overview CSV.
- `make_overlay_comparison_sheet.py`
  - Generates comparison images for inspection/documentation.

### Reference and exploratory folders

- `Optimizer/`
  - Historical optimizer code and environment definition.
- `Segmentation/`
  - Historical segmentation notes, environment definition, and exploration helpers.
- `Color_Check/`
- `color_check_scripts/`
  - Color design exploration and visualization experiments, not part of the critical runtime path.

### Frontend and static assets

- `templates/`
  - Study pages, admin UI, instructions, login, and questionnaires.
- `static/`
  - Runtime configuration, images, precomputed assets, and generated outputs.

## 6. Design Parameterization

The current adaptive design space is 6-dimensional:

- `alpha_vehicles`
- `alpha_people`
- `alpha_traffic_signs`
- `t_vehicles`
- `t_people`
- `t_traffic_signs`

The optimizer proposes values in normalized `[0, 1]` space. The `alpha_*` coordinates are transformed to displayed alpha values in `[0.1, 1.0]`, and the `t_*` coordinates select positions along the OKLCH color curves in `main.py`. Some legacy exports still expose `hue_*` aliases for compatibility, but the active parameter names are `t_*`.

The displayed colors are not stored only as abstract optimizer parameters. Each iteration also logs the actual RGBA values used per visible category, and the v2 logging additionally stores OKLCH values derived from the displayed RGB colors.

## 7. Optimization Objectives

The participant rates three aspects per trial:

- trust slider: `0..100`
- mental demand slider: `0..100`
- aesthetics radio scale: `1..7`

Internally, the code derives:

- `trust_norm = trust / 100`
- `mental_norm = mental / 100`
- `aesthetic_score = (aesthetics - 1) / 6`

The optimizer then works on:

- `obj_trust_calibration_error = ((trust_norm - reliability) ** 2) / max(reliability ** 2, (1 - reliability) ** 2)`
- `obj_mental_demand = mental_norm`
- `obj_aesthetics = aesthetic_score`

The implementation marks trust-calibration error and mental demand as smaller-is-better objectives, and aesthetics as a larger-is-better objective.

## 8. Final-Design Replay Logic

At the end of a MOBO condition:

1. The optimizer logs the final base-trial feedback.
2. `final_design_selector.py` reads `observations_evolution.csv`.
3. It filters to the requested participant/condition/group.
4. It selects a best-compromise candidate using:
   - minimum utopia distance,
   - then maximum maximin,
   - then minimum aggression.
5. The chosen design is written to `best_selection.json`.
6. The system renders one replay video with that design.
7. The replay trial is shown once more and then the setting finishes.

This replay is important because the participant's last MOBO interaction is not merely the final optimizer suggestion; it is the compromise design selected from the full logged trajectory.

## 9. Results and Logging Layout

The current code writes study output primarily into `static/results_v2/`.

Example layout:

```text
static/results_v2/
  <participant_id>/
    event_log.jsonl
    study_meta.json
    pre_study.csv
    post_study.csv
    post_study_demographics.csv
    S1__High_Static/
      iterations.csv
      post_setting.csv
    S3__High_MOBO/
      iterations.csv
      post_setting.csv
      observations_evolution.csv
      hypervolume_evolution.csv
      optimizer_state.json
      final_design.json
      best_selection.json
```

### Main output files

- `study_meta.json`
  - participant-level status snapshot
- `event_log.jsonl`
  - chronological event stream for study/session events
- `iterations.csv`
  - one row per trial, including raw answers, objective values, optimizer parameters, and overlay values
- `post_setting.csv`
  - one row per condition-level post-questionnaire
- `observations_evolution.csv`
  - MOBO observation log used by the final-design selector
- `hypervolume_evolution.csv`
  - hypervolume trace across optimization
- `optimizer_state.json`
  - optimizer snapshot for the condition
- `final_design.json`
  - final optimizer state at cleanup/finalization
- `best_selection.json`
  - best-compromise replay selection

### Legacy results file

There is also a legacy CSV at `static/results/results.csv`, but legacy writing is disabled by default:

```python
ENABLE_LEGACY_RESULTS_CSV = False
```

For current studies, `results_v2` should be treated as the primary output format.

## 10. Session and Participant Management

The app uses Flask sessions plus an in-memory lock table to prevent the same participant ID from being active in multiple browser sessions at the same time.

Important implementation details:

- participant IDs must be positive integers,
- active-participant locks time out after 3 hours,
- stale locks are cleaned up automatically,
- per-participant metadata is mirrored into `study_meta.json`,
- duplicate starts return a dedicated `participant_already_active.html` page.

This is intentionally lightweight and file-based. There is no database dependency in the current codebase.

## 11. Runtime Directory Expectations

On startup, `main.py` creates missing runtime folders if necessary, including:

- `static/videos_in_processing/`
- `static/video_segmentation/`
- `static/videos/`
- `static/orig_videos/`
- `static/results/`
- `static/results_v2/`
- model-specific subfolders under `static/videos/A`, `static/videos/B`, `static/video_segmentation/A`, and `static/video_segmentation/B`

It also fails fast if key files are missing.

### Important consequence for source-only checkouts

The current startup checks expect example segmentation files to exist:

- `static/video_segmentation/A/morning_video_01.json`
- `static/video_segmentation/B/morning_video_01.json`

If those or equivalent restored assets are not present, the app will raise `FileNotFoundError` during startup.

## 12. Required External Assets for a Fully Working Deployment

To run the full study stack from a fresh source checkout, restore or recreate the following:

### Segmentation models and code

- `models/`
  - contains segmentation checkpoints and configs expected by `custom_seg_tasks.py`
- `VLTSeg/`
  - custom modules/configs used by the `high` segmentation tier
- installed `mmsegmentation`, `mmcv`, and `mmengine`

### Runtime videos and segmentation outputs

- original videos in `static/orig_videos/`
- segmentation outputs in:
  - `static/video_segmentation/A/*.json` or `*.mask_u8.npy`
  - `static/video_segmentation/B/*.json` or `*.mask_u8.npy`

### Static-condition videos

The static conditions use pre-rendered files from `static/static_precolored/`.

In practice, helper scripts in this repository generate files such as:

- `<video_stem>_R_high.mp4`
- `<video_stem>_R_competitor.mp4`

The current `main.py` static-serving logic expects precolored assets to be resolvable from the condition-specific reliability label. If you restore or regenerate static videos, verify that the file naming convention matches the current serving logic before running participant sessions.

### Configuration files

- `static/segmentation_categories.json`
- `static/optimizer_options.json`
- optional model-specific overrides:
  - `static/optimizer_options_A.json`
  - `static/optimizer_options_B.json`

## 13. Environment Setup

The project was developed around two separate Python/Conda environments:

- a main web/optimizer environment
- a segmentation environment

This split is intentional. It avoids dependency conflicts between the web stack, optimization stack, and segmentation stack.

### Recommended Python version

- Python `3.10.x` in both environments

### Reproducible environment files

- `Optimizer/optimizer_environment.yml`
- `Segmentation/segmentation_environment.yml`

These are the best starting point if you want a close reproduction of the development setup.

### Lightweight package lists

- `installation/requirements.txt`
- `bo_latest_requirements.txt`

Notes:

- `installation/requirements.txt` is the smaller, pragmatic list for the main app.
- `bo_latest_requirements.txt` looks like a later exploratory requirements snapshot and should not automatically be treated as the canonical deployment spec.

## 14. Suggested Installation Procedure

### Option A: reproduce the archived environments

```bash
conda env create -f Optimizer/optimizer_environment.yml
conda env create -f Segmentation/segmentation_environment.yml
```

If you use different environment names, update the `SEGMENTATION_ENV` constant in `main.py`.

### Option B: create fresh environments manually

Create a main environment:

```bash
conda create -n trust_calibration_mobo python=3.10
conda activate trust_calibration_mobo
pip install -r installation/requirements.txt
pip install waitress ijson
```

Create a segmentation environment:

```bash
conda create -n segmentation_env python=3.10
conda activate segmentation_env
pip install opencv-python
pip install mmsegmentation mmcv mmengine
```

Then install any additional model-specific dependencies required by your restored `models/` and `VLTSeg/` setup.

### Optional acceleration dependencies

- CUDA-enabled PyTorch for faster overlay generation
- `ffmpeg` on the system path for video encoding
- NVIDIA NVENC-capable ffmpeg build for GPU-assisted encoding

The app can run without these, but rendering will be slower.

## 15. Running the Application

### Development mode

```bash
conda activate trust_calibration_mobo
python main.py
```

Default Flask behavior in the current code starts the server on local host, typically:

- `http://127.0.0.1:5000`

### Waitress

```bash
conda activate trust_calibration_mobo
python serve.py
```

This serves the app on:

- `http://0.0.0.0:8000`

### Main routes

- `/`
  - participant landing page
- `/admin`
  - admin panel
- `/log_in`
  - admin login page

## 16. Admin Configuration

The admin panel supports:

- downloading legacy results CSV if enabled,
- uploading new videos,
- selecting which videos are included and in which order,
- toggling skippable vs. non-skippable playback,
- choosing visible segmentation categories,
- editing optimizer bounds per visible category,
- changing optimizer settings.

### Authentication

Admin credentials are currently hard-coded in `main.py` via the `users` dictionary. This is suitable only for trusted internal use. Before wider deployment, this should be replaced with environment-based credentials or proper authentication.

## 17. Preparing Videos and Segmentation Assets

### Uploading through the admin panel

Admin upload saves a video into `static/videos_in_processing/` and spawns `video_segmentation.py` in the segmentation environment.

### Important implementation note

The current upload command in `main.py` does not pass a `--tier` flag. Since `video_segmentation.py` defaults to `competitor`, the admin upload path currently produces only the default tier unless the code is extended or the second tier is generated manually.

For a full `A/B` study setup, make sure both segmentation branches exist:

- `static/video_segmentation/A/`
- `static/video_segmentation/B/`

### Manual segmentation examples

Competitor tier:

```bash
conda activate segmentation_env
python video_segmentation.py morning_video_01.mp4 static/videos_in_processing static/orig_videos static/orig_videos_selection.txt static/video_segmentation --tier competitor
```

High tier:

```bash
conda activate segmentation_env
python video_segmentation.py morning_video_01.mp4 static/videos_in_processing static/orig_videos static/orig_videos_selection.txt static/video_segmentation --tier high
```

### Optional preprocessing for large segmentation outputs

If segmentation JSON files are very large, preprocess them once:

```bash
python preprocess_segmentation_masks.py --video static/orig_videos/morning_video_01.mp4 --seg_json static/video_segmentation/A/morning_video_01.json
```

The resulting `.mask_u8.npy` file can then be memory-mapped at runtime, which is much faster than reparsing multi-GB JSON files.

## 18. Static Video Generation

Static conditions use pre-rendered videos rather than online MOBO updates.

Relevant helper scripts:

- `make_static_videos.py`
- `make_static_videos_mobo_mid.py`
- `make_static_videos_mobo_mid_npy.py`

These scripts can be used to generate fixed-condition videos for `R_high` and `R_competitor` from segmentation outputs.

Example:

```bash
python make_static_videos_mobo_mid.py --video static/orig_videos/morning_video_01.mp4 --seg_a static/video_segmentation/A/morning_video_01.json --seg_b static/video_segmentation/B/morning_video_01.json --out_dir static/static_precolored
```

## 19. Frontend Pages and Questionnaires

The UI lives in `templates/` and currently includes:

- participant landing/start page
- instructions for static and MOBO conditions
- video player pages for skippable and non-skippable playback
- per-trial rating page
- pre-study questionnaire
- post-setting questionnaire
- final post-study and demographics questionnaire
- admin page
- login page
- duplicate-participant page

The per-trial rating page captures:

- mental demand,
- trust in the automated vehicle,
- aesthetics.

The longer questionnaires are stored separately and should be read directly from the HTML templates if exact wording matters for study replication or ethics documentation.

## 20. Configuration Files

### `static/segmentation_categories.json`

Defines:

- base segmentation colors from the model outputs,
- combined category groups,
- currently visible study categories,
- RGB/alpha bounds and alpha cutoff per visible category.

By default, the grouped categories are:

- `vehicles`
- `people`
- `traffic_signs`

### `static/optimizer_options.json`

Defines the online MOBO settings:

- `seed`
- `num_initial_samples`
- `num_iterations`
- `batch_size`
- `num_restart`
- `raw_samples`
- `mc_samples`

These can be overridden with model-specific JSON files when present.

## 21. Known Operational Caveats

These are worth knowing before reusing the project:

1. The repository is source-first, not artifact-complete.
   Large models, videos, and generated data are expected to live outside the repo.

2. Startup checks are strict.
   A clean checkout without restored segmentation assets will fail fast.

3. Admin upload currently segments only the default tier unless adapted.
   For two-model experiments, generate both `A` and `B` outputs explicitly.

4. Static-video naming needs validation.
   The static serving code and helper-script output naming should be checked together before a live study.

5. Security is minimal by design.
   Credentials are hard-coded, session state is file-based, and the app should be treated as an internal lab tool unless hardened.

6. `serve.py` requires `waitress`, which is not listed in the small `installation/requirements.txt`.

## 22. Recommended Archive Companion Material

If this repository is used as the long-term source archive, it is helpful to maintain companion storage for:

- model checkpoints and configs,
- original videos,
- segmentation outputs,
- generated static-condition videos,
- anonymized result exports,
- ethics/study documents,
- screenshots or screen recordings of the admin and participant flows.

Keeping those artifacts separate from the source repo preserves a clean code archive while still allowing full experiment reconstruction.

## 23. Suggested Future Maintenance Work

If the project is continued, these improvements would make it easier to operate and archive:

- externalize admin credentials and Flask secret key,
- replace path and environment constants with environment variables,
- unify static-video naming conventions,
- make the admin upload path generate both segmentation tiers automatically,
- move strict startup checks into a setup validator or CLI tool,
- document questionnaire wording in a dedicated versioned file,
- add automated smoke tests for the critical routes and logging logic.

## 24. Contact for Maintainers

This repository was prepared as a lab source-code archive. For practical reuse, the first questions to resolve are usually:

- where the model checkpoints are stored,
- where the original videos and segmentation outputs are stored,
- which environment snapshot is considered canonical for the next study run,
- and whether the intended use is archival reproduction or active further development.

If those four points are clear, the rest of the system is straightforward to reconstruct from this codebase.
