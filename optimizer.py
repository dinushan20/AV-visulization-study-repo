import csv
import json
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.hypervolume import Hypervolume
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)
from study_io import append_csv_row_locked, get_path_lock, write_json_locked

OFFICIAL_PARAMETER_COLUMN_NAMES = [
    "alpha_vehicles",
    "alpha_people",
    "alpha_traffic_signs",
    "t_vehicles",
    "t_people",
    "t_traffic_signs",
]

OFFICIAL_OBJECTIVE_COLUMN_NAMES = [
    "obj_trust_calibration_error",
    "obj_mental_demand",
    "obj_aesthetics",
]

LEGACY_BEST_MARKER_COLUMN = "Is" + "Best"


def _build_parameter_column_names(problem_dim: int) -> List[str]:
    if problem_dim == len(OFFICIAL_PARAMETER_COLUMN_NAMES):
        return list(OFFICIAL_PARAMETER_COLUMN_NAMES)
    return [f"param_{i+1}" for i in range(problem_dim)]


def _build_objective_column_names(num_objs: int) -> List[str]:
    if num_objs == len(OFFICIAL_OBJECTIVE_COLUMN_NAMES):
        return list(OFFICIAL_OBJECTIVE_COLUMN_NAMES)
    return [f"obj_{i+1}" for i in range(num_objs)]


def _safe_token(value: Any, default: str = "NA") -> str:
    token = str(value).strip() if value is not None else ""
    if not token:
        token = default
    invalid_chars = set('/\\:*?"<>|')
    cleaned = "".join("_" if (ch in invalid_chars or ord(ch) < 32) else ch for ch in token)
    cleaned = cleaned.strip().strip(".")
    if cleaned in ("", ".", ".."):
        return default
    return cleaned


class _PascalMoboCore:
    """
    Pascal-style MOBO core adapted for web usage (no Unity socket protocol).
    The web app feeds feedback directly via get_parameter_suggestion().
    """

    def __init__(
        self,
        *,
        problem_dim: int,
        num_objs: int,
        num_initial_samples: int,
        num_iterations: int,
        seed: int,
        batch_size: int,
        num_restart: int,
        raw_samples: int,
        mc_samples: int,
        user_id: str,
        condition_id: str,
        group_id: str,
        objective_smaller_is_better: Optional[List[bool]],
        objective_bounds: Optional[List[tuple[float, float]]],
        condition_label: str,
        results_root: str,
        participant_log_dir: Optional[str],
        condition_log_dir: Optional[str],
    ) -> None:
        if num_initial_samples < 1:
            raise ValueError("Optimizer needs at least one initial sample (num_initial_samples > 0).")
        if problem_dim < 1:
            raise ValueError("Problem dimension must be at least one.")
        if num_objs < 1:
            raise ValueError("Number of objectives must be at least one.")
        if batch_size < 1:
            raise ValueError("Batch size must be at least one.")
        if num_restart < 1 or raw_samples < 1 or mc_samples < 1:
            raise ValueError("num_restart/raw_samples/mc_samples must be >= 1.")
        if not str(user_id).strip():
            raise ValueError("user_id must be provided explicitly for each optimizer run.")
        if not str(condition_id).strip():
            raise ValueError("condition_id must be provided explicitly for each optimizer run.")

        self._tkwargs = {
            "dtype": torch.double,
            "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        }
        self._device = self._tkwargs["device"]

        self._problem_dim = problem_dim
        self._num_objs = num_objs
        self._num_initial_samples = num_initial_samples
        self._num_iterations = num_iterations
        self._seed = seed
        self._batch_size = batch_size
        self._num_restart = num_restart
        self._raw_samples = raw_samples
        self._mc_samples = mc_samples

        self._user_id = str(user_id)
        self._condition_id = str(condition_id)
        self._group_id = str(group_id or "-1")
        if objective_smaller_is_better is None:
            objective_smaller_is_better = [False] * self._num_objs
        self._objective_smaller_is_better = [bool(v) for v in objective_smaller_is_better]
        if len(self._objective_smaller_is_better) != self._num_objs:
            raise ValueError(
                "objective_smaller_is_better length must match num_objs."
            )
        if objective_bounds is None:
            self._objective_bounds = None
        else:
            self._objective_bounds = [
                (float(lo), float(hi)) for lo, hi in objective_bounds
            ]
            if len(self._objective_bounds) != self._num_objs:
                raise ValueError("objective_bounds length must match num_objs.")
            for idx, (lo, hi) in enumerate(self._objective_bounds):
                if not np.isfinite(lo) or not np.isfinite(hi):
                    raise ValueError(
                        f"Objective bounds must be finite for objective {idx + 1}, got {(lo, hi)}."
                    )
                if hi < lo:
                    raise ValueError(
                        f"Objective bounds must satisfy low <= high for objective {idx + 1}, got {(lo, hi)}."
                    )
        self._condition_label = str(condition_label or condition_id)
        self._results_root = results_root

        self._ref_point = torch.full((self._num_objs,), -1.0, **self._tkwargs)
        self._problem_bounds = torch.zeros(2, self._problem_dim, **self._tkwargs)
        self._problem_bounds[1] = 1.0

        torch.manual_seed(self._seed)
        self._train_x = draw_sobol_samples(
            bounds=self._problem_bounds,
            n=1,
            q=self._num_initial_samples,
            seed=self._seed,
        ).squeeze(0)

        self._train_obj: Optional[torch.Tensor] = None
        self._initial_feedback: List[torch.Tensor] = []
        self._new_x: Optional[torch.Tensor] = None
        self._model: Optional[SingleTaskGP] = None
        self._mll: Optional[ExactMarginalLogLikelihood] = None

        self._iteration = 0
        self._observations_logged = 0
        self._last_suggestion: Optional[torch.Tensor] = None
        self._acquisition_used = (
            "qLogNoisyExpectedHypervolumeImprovement"
        )
        self._acquisition_fallback_reason = ""

        user_token = _safe_token(self._user_id)
        cond_token = _safe_token(self._condition_id)

        self._participant_log_dir = (
            participant_log_dir
            if participant_log_dir
            else os.path.join(self._results_root, user_token)
        )
        self._condition_log_dir = (
            condition_log_dir
            if condition_log_dir
            else os.path.join(self._participant_log_dir, cond_token)
        )

        self._obs_csv = os.path.join(self._condition_log_dir, "observations_evolution.csv")
        self._hypervolume_csv = os.path.join(self._condition_log_dir, "hypervolume_evolution.csv")
        self._state_path = os.path.join(self._condition_log_dir, "optimizer_state.json")
        self._final_design_path = os.path.join(self._condition_log_dir, "final_design.json")
        self._parameter_column_names = _build_parameter_column_names(self._problem_dim)
        self._objective_column_names = _build_objective_column_names(self._num_objs)

        self._obs_headers = (
            [
                "Timestamp",
                "UserID",
                "ConditionID",
                "GroupID",
                "Iteration",
                "Phase",
                "IsPareto",
            ]
            + self._parameter_column_names
            + self._objective_column_names
        )
        self._hv_headers = [
            "Timestamp",
            "UserID",
            "ConditionID",
            "GroupID",
            "Iteration",
            "Hypervolume",
        ]

        for path in [self._participant_log_dir, self._condition_log_dir]:
            os.makedirs(path, exist_ok=True)
        self._ensure_observation_file(self._obs_csv)
        self._ensure_hypervolume_file(self._hypervolume_csv)
        self.write_state()

    @property
    def options_dict(self) -> Dict[str, Any]:
        return {
            "seed": self._seed,
            "num_initial_samples": self._num_initial_samples,
            "num_iterations": self._num_iterations,
            "batch_size": self._batch_size,
            "num_restart": self._num_restart,
            "raw_samples": self._raw_samples,
            "mc_samples": self._mc_samples,
            "acquisition": self._acquisition_used,
            "group_id": self._group_id,
            "objective_smaller_is_better": self._objective_smaller_is_better,
            "objective_bounds": self._objective_bounds,
        }

    @property
    def current_iteration(self) -> int:
        return self._iteration

    @property
    def total_iterations(self) -> int:
        return self._num_initial_samples + self._num_iterations

    @property
    def final_iteration_reached(self) -> bool:
        return self._iteration >= self.total_iterations

    def next_suggestion(self, feedback: List[float]) -> np.ndarray:
        if self.final_iteration_reached:
            raise RuntimeError(
                "Optimizer has no more suggestions because max iterations were reached."
            )

        if self._iteration > 0 and len(feedback) != self._num_objs:
            raise ValueError(
                f"Feedback must contain {self._num_objs} objectives, got {len(feedback)}."
            )

        self._iteration += 1

        if self._iteration == 1:
            suggestion = self._train_x[0].detach().clone()
            self._last_suggestion = suggestion
            self.write_state()
            return suggestion.cpu().numpy()

        feedback_tensor = torch.tensor(feedback, **self._tkwargs)
        model_feedback_tensor = self._to_model_objectives(feedback_tensor)
        if self._last_suggestion is None:
            raise RuntimeError("Internal state error: missing last suggestion for received feedback.")

        self._append_observation(self._last_suggestion, feedback_tensor)

        if self._iteration <= self._num_initial_samples + 1:
            self._initial_feedback.append(model_feedback_tensor)
            if self._iteration < self._num_initial_samples + 1:
                suggestion = self._train_x[self._iteration - 1].detach().clone()
                self._last_suggestion = suggestion
                self.write_state()
                return suggestion.cpu().numpy()

        if self._iteration == self._num_initial_samples + 1:
            self._train_obj = torch.stack(self._initial_feedback, dim=0)
            self._mll, self._model = self._initialize_model(self._train_x, self._train_obj)
        else:
            if self._train_obj is None or self._new_x is None:
                raise RuntimeError("Internal state error: missing training data for optimization step.")
            self._train_x = torch.cat([self._train_x, self._new_x], dim=0)
            self._train_obj = torch.cat([self._train_obj, model_feedback_tensor.unsqueeze(0)], dim=0)
            self._mll, self._model = self._initialize_model(self._train_x, self._train_obj)

        if self._mll is None or self._model is None:
            raise RuntimeError("Internal state error: optimizer model was not initialized.")

        fit_gpytorch_mll(self._mll)
        self._new_x = self._optimize_candidates(self._model)
        suggestion = self._new_x[0].detach().clone()
        self._last_suggestion = suggestion
        self.write_state()
        return suggestion.cpu().numpy()

    def force_advance_iteration(self) -> None:
        self._iteration += 1
        self.write_state()

    def record_feedback_only(self, feedback: List[float]) -> None:
        if len(feedback) != self._num_objs:
            raise ValueError(
                f"Feedback must contain {self._num_objs} objectives, got {len(feedback)}."
            )
        if self._last_suggestion is None:
            raise RuntimeError("No suggestion available to pair with the provided feedback.")
        feedback_tensor = torch.tensor(feedback, **self._tkwargs)
        self._append_observation(self._last_suggestion, feedback_tensor)
        self.write_state()

    def record_final_design_feedback(
        self,
        feedback: List[float],
        *,
        parameter_values: List[float],
        iteration: Optional[int] = None,
    ) -> None:
        if len(feedback) != self._num_objs:
            raise ValueError(
                f"Feedback must contain {self._num_objs} objectives, got {len(feedback)}."
            )
        if len(parameter_values) != self._problem_dim:
            raise ValueError(
                f"parameter_values must contain {self._problem_dim} entries, got {len(parameter_values)}."
            )

        feedback_tensor = torch.tensor(feedback, **self._tkwargs)
        parameter_tensor = torch.tensor(parameter_values, **self._tkwargs)
        self._last_suggestion = parameter_tensor.detach().clone()
        self._append_observation(
            parameter_tensor,
            feedback_tensor,
            phase="finaldesign",
            iteration=iteration,
            marker_value="NULL",
            count_observation=False,
            recompute_flags=False,
            log_hypervolume=False,
        )
        self.write_state()

    def finalize(self, final_design: Optional[Any] = None, extra_state: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "timestamp": self._timestamp(),
            "user_id": self._user_id,
            "condition_id": self._condition_id,
            "group_id": self._group_id,
            "condition_label": self._condition_label,
            "acquisition": self._acquisition_used,
            "acquisition_fallback_reason": self._acquisition_fallback_reason,
            "iteration": self._iteration,
            "observations_logged": self._observations_logged,
            "final_design": final_design
            if final_design is not None
            else self._tensor_to_list(self._last_suggestion),
            "extra_state": extra_state or {},
        }
        self._write_json(self._final_design_path, payload)
        self.write_state(extra_state=extra_state, final_design=payload["final_design"])

    def write_state(
        self,
        *,
        extra_state: Optional[Dict[str, Any]] = None,
        final_design: Optional[Any] = None,
    ) -> None:
        state = {
            "timestamp": self._timestamp(),
            "user_id": self._user_id,
            "condition_id": self._condition_id,
            "group_id": self._group_id,
            "condition_label": self._condition_label,
            "acquisition": self._acquisition_used,
            "acquisition_fallback_reason": self._acquisition_fallback_reason,
            "options": self.options_dict,
            "iteration": self._iteration,
            "total_iterations": self.total_iterations,
            "final_iteration_reached": self.final_iteration_reached,
            "observations_logged": self._observations_logged,
            "last_suggestion": self._tensor_to_list(self._last_suggestion),
            "train_x": self._tensor_to_list(self._train_x),
            "train_obj": self._tensor_to_list(self._train_obj),
            "final_design": final_design,
            "extra_state": extra_state or {},
        }
        self._write_json(self._state_path, state)

    def _initialize_model(
        self, train_x: torch.Tensor, train_obj: torch.Tensor
    ) -> tuple[ExactMarginalLogLikelihood, SingleTaskGP]:
        model = SingleTaskGP(train_x, train_obj)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        return mll, model

    def _optimize_candidates(self, model: SingleTaskGP) -> torch.Tensor:
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([self._mc_samples]), seed=self._seed)
        baseline = model.train_inputs[0]
        if baseline.dim() == 3:
            baseline = baseline[0]

        acq = qLogNoisyExpectedHypervolumeImprovement(
            model=model,
            ref_point=self._ref_point.tolist(),
            X_baseline=baseline,
            sampler=sampler,
            prune_baseline=True,
        )
        self._acquisition_used = "qLogNoisyExpectedHypervolumeImprovement"
        self._acquisition_fallback_reason = ""

        candidates, _ = optimize_acqf(
            acq_function=acq,
            bounds=self._problem_bounds,
            q=self._batch_size,
            num_restarts=self._num_restart,
            raw_samples=self._raw_samples,
            options={"batch_limit": 5, "maxiter": 200},
            sequential=True,
        )
        return candidates.detach()

    def _append_observation(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        phase: Optional[str] = None,
        iteration: Optional[int] = None,
        marker_value: str = "FALSE",
        count_observation: bool = True,
        recompute_flags: bool = True,
        log_hypervolume: bool = True,
    ) -> None:
        if count_observation:
            self._observations_logged += 1
            row_iteration = self._observations_logged
        else:
            row_iteration = iteration if iteration is not None else (self._observations_logged + 1)

        if phase is None:
            phase = (
                "sampling"
                if self._observations_logged <= self._num_initial_samples
                else "optimization"
            )
        row: Dict[str, Any] = {
            "Timestamp": self._timestamp(),
            "UserID": self._user_id,
            "ConditionID": self._condition_id,
            "GroupID": self._group_id,
            "Iteration": row_iteration,
            "Phase": phase,
            "IsPareto": marker_value,
        }
        x_vals = self._tensor_to_list(x) or []
        y_vals = self._tensor_to_list(y) or []
        for i, column_name in enumerate(self._parameter_column_names):
            row[column_name] = x_vals[i] if i < len(x_vals) else ""
        for i, column_name in enumerate(self._objective_column_names):
            row[column_name] = y_vals[i] if i < len(y_vals) else ""

        self._append_csv_row(self._obs_csv, row)
        if recompute_flags:
            self._recompute_context_pareto_flags(self._obs_csv)
        if log_hypervolume:
            self._append_hypervolume_row()

    def _ensure_observation_file(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        path_lock = get_path_lock(path)
        with path_lock:
            if (not os.path.exists(path)) or os.path.getsize(path) == 0:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self._obs_headers)
                    writer.writeheader()
                return

            with open(path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)
                original_headers = [h for h in (reader.fieldnames or []) if h]

            existing_headers = [h for h in original_headers if h != LEGACY_BEST_MARKER_COLUMN]
            cleaned_rows = []
            for row in existing_rows:
                cleaned_row = dict(row)
                cleaned_row.pop(LEGACY_BEST_MARKER_COLUMN, None)
                cleaned_rows.append(cleaned_row)

            if not existing_headers:
                merged_headers = list(self._obs_headers)
            else:
                merged_headers = list(existing_headers)
                for required in self._obs_headers:
                    if required not in merged_headers:
                        merged_headers.append(required)

            needs_rewrite = (LEGACY_BEST_MARKER_COLUMN in original_headers) or (merged_headers != original_headers)
            if not needs_rewrite:
                return

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_headers, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(cleaned_rows)

    def _append_csv_row(self, path: str, row: Dict[str, Any]) -> None:
        append_csv_row_locked(path, row)

    def _ensure_hypervolume_file(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        path_lock = get_path_lock(path)
        with path_lock:
            if (not os.path.exists(path)) or os.path.getsize(path) == 0:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=self._hv_headers)
                    writer.writeheader()
                return

            with open(path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_rows = list(reader)
                existing_headers = [h for h in (reader.fieldnames or []) if h]

            merged_headers = list(existing_headers) if existing_headers else list(self._hv_headers)
            for required in self._hv_headers:
                if required not in merged_headers:
                    merged_headers.append(required)

            if merged_headers == existing_headers:
                return

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_headers, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(existing_rows)

    def _append_hypervolume_row(self) -> None:
        hv_value = self._compute_context_hypervolume()
        row = {
            "Timestamp": self._timestamp(),
            "UserID": self._user_id,
            "ConditionID": self._condition_id,
            "GroupID": self._group_id,
            "Iteration": self._observations_logged,
            "Hypervolume": hv_value,
        }
        append_csv_row_locked(self._hypervolume_csv, row)

    def _compute_context_hypervolume(self) -> float:
        if (not os.path.exists(self._obs_csv)) or os.path.getsize(self._obs_csv) == 0:
            return 0.0

        points: List[List[float]] = []
        obs_lock = get_path_lock(self._obs_csv)
        with obs_lock:
            with open(self._obs_csv, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if not row:
                        continue
                    if (
                        str(row.get("UserID", "")).strip() != self._user_id
                        or str(row.get("ConditionID", "")).strip() != self._condition_id
                        or str(row.get("GroupID", "-1")).strip() != self._group_id
                    ):
                        continue
                    if str(row.get("Phase", "")).strip().lower() == "finaldesign":
                        continue
                    try:
                        point = [
                            float(row.get(column_name, ""))
                            for column_name in self._objective_column_names
                        ]
                    except ValueError:
                        continue
                    if not np.all(np.isfinite(point)):
                        continue
                    points.append(self._to_model_point(point))

        if not points:
            return 0.0

        pareto_flags = self._pareto_mask(points)
        pareto_points = [points[i] for i, keep in enumerate(pareto_flags) if keep]
        if not pareto_points:
            return 0.0

        try:
            hv = Hypervolume(ref_point=self._ref_point.detach().cpu())
            pareto_tensor = torch.tensor(pareto_points, dtype=torch.double)
            value = hv.compute(pareto_tensor)
            return float(value.item() if hasattr(value, "item") else value)
        except Exception:
            return 0.0

    def _recompute_context_pareto_flags(self, path: str) -> None:
        if (not os.path.exists(path)) or os.path.getsize(path) == 0:
            return

        path_lock = get_path_lock(path)
        with path_lock:
            with open(path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                headers = [h for h in (reader.fieldnames or self._obs_headers) if h != LEGACY_BEST_MARKER_COLUMN]
            if not rows:
                return

            context_indices: List[int] = []
            points: List[List[float]] = []
            for idx, row in enumerate(rows):
                if (
                    str(row.get("UserID", "")).strip() != self._user_id
                    or str(row.get("ConditionID", "")).strip() != self._condition_id
                    or str(row.get("GroupID", "-1")).strip() != self._group_id
                ):
                    continue
                if str(row.get("Phase", "")).strip().lower() == "finaldesign":
                    continue
                try:
                    point = [
                        float(row.get(column_name, ""))
                        for column_name in self._objective_column_names
                    ]
                except ValueError:
                    continue
                if not np.all(np.isfinite(point)):
                    continue
                context_indices.append(idx)
                points.append(self._to_model_point(point))

            pareto_flags = self._pareto_mask(points)
            for local_idx, row_idx in enumerate(context_indices):
                is_pareto = pareto_flags[local_idx]
                rows[row_idx]["IsPareto"] = "TRUE" if is_pareto else "FALSE"

            for row in rows:
                row.pop(LEGACY_BEST_MARKER_COLUMN, None)

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

    def _pareto_mask(self, points: List[List[float]]) -> List[bool]:
        n = len(points)
        if n == 0:
            return []
        m = len(points[0])
        flags = [True] * n
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                no_worse = True
                strictly_better = False
                for k in range(m):
                    if points[j][k] < points[i][k]:
                        no_worse = False
                        break
                    if points[j][k] > points[i][k]:
                        strictly_better = True
                if no_worse and strictly_better:
                    flags[i] = False
                    break
        return flags

    def _to_model_objectives(self, y: torch.Tensor) -> torch.Tensor:
        if y.dim() != 1 or y.shape[0] != self._num_objs:
            raise ValueError(
                f"Objective tensor must have shape ({self._num_objs},), got {tuple(y.shape)}."
            )
        values = [self._normalize_objective_value(float(y[i].item()), i) for i in range(self._num_objs)]
        return torch.tensor(values, **self._tkwargs)

    def _to_model_point(self, point: List[float]) -> List[float]:
        if len(point) != self._num_objs:
            raise ValueError(f"Objective point length must be {self._num_objs}, got {len(point)}.")
        return [self._normalize_objective_value(float(point[i]), i) for i in range(self._num_objs)]

    def _normalize_objective_value(self, value: float, idx: int) -> float:
        if self._objective_bounds is None:
            return -value if self._objective_smaller_is_better[idx] else value

        lo, hi = self._objective_bounds[idx]
        eps = 1e-9
        if hi == lo:
            if not math.isclose(value, lo, rel_tol=0.0, abs_tol=eps):
                raise ValueError(
                    f"Objective {idx + 1} value {value} is out of bounds for degenerate interval [{lo}, {hi}]."
                )
            normalized = 0.0
        else:
            if value < (lo - eps) or value > (hi + eps):
                raise ValueError(
                    f"Objective {idx + 1} value {value} is out of bounds [{lo}, {hi}]."
                )
            normalized = (value - lo) / (hi - lo) * 2.0 - 1.0

        if self._objective_smaller_is_better[idx]:
            normalized = -normalized
        return float(max(-1.0, min(1.0, normalized)))

    def _write_json(self, path: str, payload: Dict[str, Any]) -> None:
        write_json_locked(path, payload)

    def _timestamp(self) -> str:
        return datetime.utcnow().isoformat(timespec="seconds") + "Z"

    def _tensor_to_list(self, value: Optional[torch.Tensor]) -> Optional[List[Any]]:
        if value is None:
            return None
        arr = value.detach().cpu().numpy()
        if arr.ndim == 0:
            return [float(arr)]
        if arr.ndim == 1:
            return [float(v) for v in arr.tolist()]
        return [[float(v) for v in row] for row in arr.tolist()]


class MOBO_Optimizer:
    """
    Thin adapter kept compatible with the existing web application interface.
    """

    def __init__(
        self,
        problem_dim: int,
        num_objs: int,
        num_initial_samples: int = 1,
        num_iterations: int = 1,
        seed: int = 1,
        batch_size: int = 1,
        num_restart: int = 10,
        raw_samples: int = 2048,
        mc_samples: int = 512,
        user_id: Optional[str] = None,
        condition_id: Optional[str] = None,
        group_id: Optional[str] = None,
        objective_smaller_is_better: Optional[List[bool]] = None,
        objective_bounds: Optional[List[tuple[float, float]]] = None,
        condition_label: Optional[str] = None,
        results_root: str = os.path.join("static", "results_v2"),
        participant_log_dir: Optional[str] = None,
        condition_log_dir: Optional[str] = None,
    ) -> None:
        self._core = _PascalMoboCore(
            problem_dim=problem_dim,
            num_objs=num_objs,
            num_initial_samples=num_initial_samples,
            num_iterations=num_iterations,
            seed=seed,
            batch_size=batch_size,
            num_restart=num_restart,
            raw_samples=raw_samples,
            mc_samples=mc_samples,
            user_id=str(user_id) if user_id is not None else "",
            condition_id=str(condition_id) if condition_id is not None else "",
            group_id=str(group_id) if group_id is not None else "-1",
            objective_smaller_is_better=objective_smaller_is_better,
            objective_bounds=objective_bounds,
            condition_label=str(condition_label or condition_id or ""),
            results_root=results_root,
            participant_log_dir=participant_log_dir,
            condition_log_dir=condition_log_dir,
        )

    def get_parameter_suggestion(self, feedback: List[float]) -> np.ndarray:
        return self._core.next_suggestion(feedback)

    def finalize(self, final_design: Optional[Any] = None, extra_state: Optional[Dict[str, Any]] = None) -> None:
        self._core.finalize(final_design=final_design, extra_state=extra_state)

    def record_feedback_only(self, feedback: List[float]) -> None:
        self._core.record_feedback_only(feedback)

    def record_final_design_feedback(
        self,
        feedback: List[float],
        *,
        parameter_values: List[float],
        iteration: Optional[int] = None,
    ) -> None:
        self._core.record_final_design_feedback(
            feedback,
            parameter_values=parameter_values,
            iteration=iteration,
        )

    @property
    def options_dict(self) -> Dict[str, Any]:
        return self._core.options_dict

    @property
    def current_iteration(self) -> int:
        return self._core.current_iteration

    @property
    def num_iterations(self) -> int:
        return self._core.total_iterations

    @property
    def final_iteration_reached(self) -> bool:
        return self._core.final_iteration_reached

    def increase_iteration(self) -> None:
        self._core.force_advance_iteration()


if __name__ == "__main__":
    print("testing optimizer")
    optimizer = MOBO_Optimizer(
        problem_dim=6,
        num_objs=3,
        num_initial_samples=5,
        num_iterations=15,
        seed=1,
        batch_size=1,
        num_restart=10,
        raw_samples=512,
        mc_samples=64,
        user_id="debug_user",
        condition_id="debug_condition",
    )

    suggestion = optimizer.get_parameter_suggestion([])
    print("Suggestion 1:", suggestion)
    while not optimizer.final_iteration_reached:
        suggestion = optimizer.get_parameter_suggestion(feedback=[0.1, 0.2, 0.3])
        print("Next suggestion:", suggestion)
