import csv
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


class FinalDesignSelectionError(Exception):
    pass


@dataclass(frozen=True)
class FinalDesignSelectionResult:
    iteration: int
    parameter_values: Dict[str, float]
    objective_values: Dict[str, float]
    utopia_distance: float
    maximin: float
    aggression: float
    source_csv_path: str


@dataclass
class _Row:
    iteration: int
    parameter_values: List[float]
    objective_values: List[float]
    objective_normalized: List[float]
    is_candidate: bool
    utopia_distance: float = 0.0
    maximin: float = 0.0
    aggression: float = 0.0


def select_final_design(
    *,
    csv_path: str,
    user_id: str,
    condition_id: str,
    group_id: str = "-1",
    parameter_columns: Sequence[str],
    objective_columns: Sequence[str],
    parameter_column_aliases: Optional[Dict[str, Sequence[str]]] = None,
    objective_column_aliases: Optional[Dict[str, Sequence[str]]] = None,
    objective_smaller_is_better: Optional[Sequence[bool]] = None,
    parameter_bounds: Optional[Sequence[Tuple[float, float]]] = None,
    distance_epsilon: float = 1e-8,
    maximin_epsilon: float = 1e-8,
    aggression_epsilon: float = 1e-8,
) -> FinalDesignSelectionResult:
    raw_parameter_columns = list(parameter_columns)
    raw_objective_columns = list(objective_columns)

    if objective_smaller_is_better is None:
        objective_smaller_is_better = [False] * len(raw_objective_columns)
    else:
        objective_smaller_is_better = list(objective_smaller_is_better)
    if len(objective_smaller_is_better) != len(raw_objective_columns):
        raise FinalDesignSelectionError(
            "objective_smaller_is_better length must match objective_columns length."
        )

    if parameter_bounds is None:
        parameter_bounds = [(0.0, 1.0) for _ in raw_parameter_columns]
    else:
        parameter_bounds = list(parameter_bounds)
    if len(parameter_bounds) != len(raw_parameter_columns):
        raise FinalDesignSelectionError(
            "parameter_bounds length must match parameter_columns length."
        )

    effective_parameters, effective_bounds = _build_effective_parameter_entries(
        raw_parameter_columns, parameter_bounds
    )
    effective_objectives, effective_directions = _build_effective_objective_entries(
        raw_objective_columns, objective_smaller_is_better
    )
    normalized_parameter_aliases = _normalize_column_aliases(parameter_column_aliases)
    normalized_objective_aliases = _normalize_column_aliases(objective_column_aliases)
    if not effective_parameters:
        raise FinalDesignSelectionError("No parameter columns were provided.")
    if not effective_objectives:
        raise FinalDesignSelectionError("No objective columns were provided.")

    rows, has_is_pareto, has_is_best = _read_rows(
        csv_path=csv_path,
        expected_user_id=_normalize_context_token(user_id),
        expected_condition_id=_normalize_context_token(condition_id),
        expected_group_id=_normalize_context_token(group_id),
        parameter_columns=effective_parameters,
        objective_columns=effective_objectives,
        parameter_column_aliases=normalized_parameter_aliases,
        objective_column_aliases=normalized_objective_aliases,
    )
    if not rows:
        raise FinalDesignSelectionError(
            "No valid observation rows found for the requested context."
        )

    _normalize_objectives(rows, effective_directions)
    candidates = [r for r in rows if r.is_candidate]
    if not candidates:
        if has_is_pareto or has_is_best:
            raise FinalDesignSelectionError(
                "No candidate rows marked in IsPareto/IsBest for this context."
            )
        candidates = rows

    _compute_metrics(
        candidates=candidates,
        all_rows=rows,
        parameter_bounds=effective_bounds,
    )

    tie_set = _argmin_with_ties(candidates, key=lambda r: r.utopia_distance, eps=distance_epsilon)
    if len(tie_set) > 1:
        tie_set = _argmax_with_ties(tie_set, key=lambda r: r.maximin, eps=maximin_epsilon)
    if len(tie_set) > 1:
        tie_set = _argmin_with_ties(tie_set, key=lambda r: r.aggression, eps=aggression_epsilon)

    best = sorted(
        tie_set,
        key=lambda r: (r.iteration, r.utopia_distance, -r.maximin, r.aggression),
    )[0]

    param_map = {
        effective_parameters[i]: float(best.parameter_values[i])
        for i in range(len(effective_parameters))
    }
    obj_map = {
        effective_objectives[i]: float(best.objective_values[i])
        for i in range(len(effective_objectives))
    }

    return FinalDesignSelectionResult(
        iteration=best.iteration,
        parameter_values=param_map,
        objective_values=obj_map,
        utopia_distance=float(best.utopia_distance),
        maximin=float(best.maximin),
        aggression=float(best.aggression),
        source_csv_path=csv_path,
    )


def _build_effective_parameter_entries(
    parameter_columns: Sequence[str],
    parameter_bounds: Sequence[Tuple[float, float]],
) -> tuple[List[str], List[Tuple[float, float]]]:
    names: List[str] = []
    bounds: List[Tuple[float, float]] = []
    seen = set()
    for idx, raw in enumerate(parameter_columns):
        key = str(raw).strip() if raw is not None else ""
        if not key:
            continue
        lowered = key.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        names.append(key)
        bounds.append((float(parameter_bounds[idx][0]), float(parameter_bounds[idx][1])))
    return names, bounds


def _build_effective_objective_entries(
    objective_columns: Sequence[str],
    objective_smaller_is_better: Sequence[bool],
) -> tuple[List[str], List[bool]]:
    names: List[str] = []
    directions: List[bool] = []
    seen = set()
    for idx, raw in enumerate(objective_columns):
        key = str(raw).strip() if raw is not None else ""
        if not key:
            continue
        lowered = key.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        names.append(key)
        directions.append(bool(objective_smaller_is_better[idx]))
    return names, directions


def _read_rows(
    *,
    csv_path: str,
    expected_user_id: str,
    expected_condition_id: str,
    expected_group_id: str,
    parameter_columns: Sequence[str],
    objective_columns: Sequence[str],
    parameter_column_aliases: Dict[str, List[str]],
    objective_column_aliases: Dict[str, List[str]],
) -> tuple[List[_Row], bool, bool]:
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = None
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;")
        except Exception:
            dialect = None

        if dialect is not None:
            reader = csv.DictReader(f, dialect=dialect)
        else:
            reader = csv.DictReader(f)
        raw_headers = [h for h in (reader.fieldnames or []) if h]
        header_lookup: Dict[str, str] = {}
        for h in raw_headers:
            key = h.strip().lower()
            if key and key not in header_lookup:
                header_lookup[key] = h

        def _col(name: str) -> Optional[str]:
            return header_lookup.get(name.lower())

        iteration_col = _col("Iteration")
        if iteration_col is None:
            raise FinalDesignSelectionError("CSV column 'Iteration' is missing.")

        resolved_param_cols, missing_params = _resolve_expected_columns(
            expected_columns=parameter_columns,
            column_lookup=_col,
            column_aliases=parameter_column_aliases,
        )
        if missing_params:
            raise FinalDesignSelectionError(
                f"Missing parameter columns in CSV: {missing_params}"
            )

        resolved_obj_cols, missing_objs = _resolve_expected_columns(
            expected_columns=objective_columns,
            column_lookup=_col,
            column_aliases=objective_column_aliases,
        )
        if missing_objs:
            raise FinalDesignSelectionError(
                f"Missing objective columns in CSV: {missing_objs}"
            )

        phase_col = _col("Phase")
        is_pareto_col = _col("IsPareto")
        is_best_col = _col("IsBest")
        user_col = _col("UserID")
        condition_col = _col("ConditionID")
        group_col = _col("GroupID")

        has_phase = phase_col is not None
        has_is_pareto = is_pareto_col is not None
        has_is_best = is_best_col is not None
        if user_col is None or condition_col is None or group_col is None:
            raise FinalDesignSelectionError(
                "CSV is missing required context columns for final-design selection. "
                "Expected columns: UserID, ConditionID, GroupID."
            )

        rows: List[_Row] = []
        for row_dict in reader:
            if not row_dict:
                continue

            if has_phase and str(row_dict.get(phase_col, "")).strip().lower() == "finaldesign":
                continue

            if _normalize_context_token(row_dict.get(user_col)) != expected_user_id:
                continue
            if _normalize_context_token(row_dict.get(condition_col)) != expected_condition_id:
                continue
            if _normalize_context_token(row_dict.get(group_col)) != expected_group_id:
                continue

            try:
                iteration = int(str(row_dict.get(iteration_col, "")).strip())
            except Exception:
                continue

            try:
                pvals = [float(row_dict[c]) for c in resolved_param_cols]
                ovals = [float(row_dict[c]) for c in resolved_obj_cols]
            except Exception:
                continue

            if not all(math.isfinite(v) for v in pvals + ovals):
                continue

            is_candidate = True
            if has_is_pareto:
                is_candidate = _parse_bool_like(row_dict.get(is_pareto_col), default=False)
            elif has_is_best:
                is_candidate = _parse_bool_like(row_dict.get(is_best_col), default=False)

            rows.append(
                _Row(
                    iteration=iteration,
                    parameter_values=pvals,
                    objective_values=ovals,
                    objective_normalized=[0.0] * len(ovals),
                    is_candidate=is_candidate,
                )
            )

    return rows, has_is_pareto, has_is_best


def _normalize_column_aliases(
    raw_aliases: Optional[Dict[str, Sequence[str]]]
) -> Dict[str, List[str]]:
    normalized: Dict[str, List[str]] = {}
    for key, raw_values in (raw_aliases or {}).items():
        canonical = str(key).strip()
        if not canonical:
            continue
        bucket: List[str] = []
        seen = set()
        for raw_value in raw_values:
            alias = str(raw_value).strip()
            lowered = alias.lower()
            if not alias or lowered in seen:
                continue
            seen.add(lowered)
            bucket.append(alias)
        if bucket:
            normalized[canonical.lower()] = bucket
    return normalized


def _resolve_expected_columns(
    *,
    expected_columns: Sequence[str],
    column_lookup,
    column_aliases: Dict[str, List[str]],
) -> tuple[List[str], List[str]]:
    resolved_columns: List[str] = []
    missing_columns: List[str] = []

    for raw_name in expected_columns:
        expected_name = str(raw_name).strip()
        if not expected_name:
            continue

        mapped = column_lookup(expected_name)
        if mapped is None:
            for alias in column_aliases.get(expected_name.lower(), []):
                mapped = column_lookup(alias)
                if mapped is not None:
                    break

        if mapped is None:
            missing_columns.append(expected_name)
        else:
            resolved_columns.append(mapped)

    return resolved_columns, missing_columns


def _normalize_objectives(rows: List[_Row], smaller_is_better: Sequence[bool]) -> None:
    n_obj = len(smaller_is_better)
    min_v = [float("inf")] * n_obj
    max_v = [float("-inf")] * n_obj

    for row in rows:
        for j in range(n_obj):
            directed = -row.objective_values[j] if smaller_is_better[j] else row.objective_values[j]
            if directed < min_v[j]:
                min_v[j] = directed
            if directed > max_v[j]:
                max_v[j] = directed

    for row in rows:
        for j in range(n_obj):
            directed = -row.objective_values[j] if smaller_is_better[j] else row.objective_values[j]
            denom = max_v[j] - min_v[j]
            norm = 0.5 if abs(denom) < 1e-12 else (directed - min_v[j]) / denom
            row.objective_normalized[j] = _clamp01(norm)


def _compute_metrics(
    *,
    candidates: List[_Row],
    all_rows: List[_Row],
    parameter_bounds: Sequence[Tuple[float, float]],
) -> None:
    n_obj = len(candidates[0].objective_normalized) if candidates else 0
    for row in candidates:
        dist_sq = 0.0
        maximin = float("inf")
        for j in range(n_obj):
            delta = 1.0 - row.objective_normalized[j]
            dist_sq += delta * delta
            if row.objective_normalized[j] < maximin:
                maximin = row.objective_normalized[j]
        row.utopia_distance = math.sqrt(dist_sq)
        row.maximin = maximin

    n_param = len(parameter_bounds)
    min_param = [float("inf")] * n_param
    max_param = [float("-inf")] * n_param

    for row in all_rows:
        for j in range(n_param):
            v = row.parameter_values[j]
            if v < min_param[j]:
                min_param[j] = v
            if v > max_param[j]:
                max_param[j] = v

    baseline_norm = [0.5] * n_param
    for j in range(n_param):
        lo, hi = parameter_bounds[j]
        baseline_raw = 0.5 * (float(lo) + float(hi))
        baseline_norm[j] = _normalize01(baseline_raw, min_param[j], max_param[j])

    for row in candidates:
        sq = 0.0
        for j in range(n_param):
            row_norm = _normalize01(row.parameter_values[j], min_param[j], max_param[j])
            d = row_norm - baseline_norm[j]
            sq += d * d
        row.aggression = math.sqrt(sq)


def _argmin_with_ties(items: List[_Row], key, eps: float) -> List[_Row]:
    best = min(key(x) for x in items)
    tol = max(0.0, float(eps))
    return [x for x in items if abs(key(x) - best) <= tol]


def _argmax_with_ties(items: List[_Row], key, eps: float) -> List[_Row]:
    best = max(key(x) for x in items)
    tol = max(0.0, float(eps))
    return [x for x in items if abs(key(x) - best) <= tol]


def _parse_bool_like(raw: Optional[str], default: bool) -> bool:
    if raw is None:
        return default
    value = str(raw).strip()
    if not value:
        return default
    if value == "1":
        return True
    if value == "0":
        return False
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    return default


def _normalize_context_token(value: Optional[str], default: str = "-1") -> str:
    token = str(value).strip() if value is not None else ""
    return token if token else default


def _clamp01(value: float) -> float:
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _normalize01(value: float, min_v: float, max_v: float) -> float:
    denom = max_v - min_v
    if abs(denom) < 1e-12:
        return 0.5
    return _clamp01((value - min_v) / denom)
