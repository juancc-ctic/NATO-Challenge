"""Clasificador cinemático de tipo de ala (Fixed Wing UAS vs Rotary Wing UAS).

Módulo aislado para entrenar y validar con Leave-One-Flight-Out (LOFO) a partir
de `ground_truth.parquet`, calculando todas las features exclusivamente desde
`(n, e, u, ts_ms)` en ventanas temporales de 30 segundos.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

FIXED_WING_LABEL = "Fixed Wing UAS"
ROTARY_WING_LABEL = "Rotary Wing UAS"
UNKNOWN_LABEL = "Unknown"
NOT_APPLICABLE_LABEL = "Not Applicable"

DEFAULT_MODEL_TYPES: dict[str, str] = {
    "heidrun": "Fixed Wing",
    "vector": "Fixed Wing",
    "rq": "Fixed Wing",
    "fpv": "Rotary Wing (FPV)",
    "skyranger": "Rotary Wing",
    "dji": "Rotary Wing",
    "mavic": "Rotary Wing",
    "matrice": "Rotary Wing",
    "autel": "Rotary Wing",
    "anafi": "Rotary Wing",
    "skydio": "Rotary Wing",
}

KINEMATIC_FEATURES: list[str] = [
    "vh_p10",
    "vh_p50",
    "vh_p95",
    "vh_cv",
    "hover_frac",
    "slow_frac",
    "vz_abs_p90",
    "vz_std",
    "climb_angle_abs_p90",
    "vertical_climb_frac",
    "helical_climb_frac",
    "ah_p90",
    "centripetal_ratio",
    "curvature_p50",
    "curvature_p90",
    "log_turn_radius_p25",
    "abs_yaw_rate_p50",
    "abs_yaw_rate_p90",
    "turn_consistency",
    "straightness",
]

ALTITUDE_FEATURES: list[str] = [
    "u_median",
    "u_iqr",
]


@dataclass(frozen=True)
class ClassifierConfig:
    gt_path: Path
    config_path: Path | None = None
    window_sec: float = 30.0
    stride_sec: float = 30.0
    min_window_sec: float = 12.0
    resample_dt: float = 1.0
    max_gap_sec: float = 10.0
    model_name: str = "logreg"
    logreg_c: float = 0.5
    use_altitude: bool = True
    min_flight_u_span: float = 12.0
    min_flight_disp: float = 80.0
    min_flight_vh_p95: float = 5.0


# ---------------------------------------------------------------------------
# Carga de configuración y mapeo de etiquetas
# ---------------------------------------------------------------------------

def _find_model_types(obj: Any) -> dict[str, str] | None:
    if isinstance(obj, dict):
        if "model_types" in obj and isinstance(obj["model_types"], dict):
            return {str(k).lower(): str(v) for k, v in obj["model_types"].items()}
        for value in obj.values():
            found = _find_model_types(value)
            if found is not None:
                return found
    return None


def load_model_types(config_path: Path | None) -> dict[str, str]:
    if config_path is None or not config_path.exists():
        return dict(DEFAULT_MODEL_TYPES)
    with config_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh)
    found = _find_model_types(raw_cfg)
    return found if found else dict(DEFAULT_MODEL_TYPES)


def map_flight_to_wing_class(row: pd.Series, model_types: dict[str, str]) -> str:
    """Mapea un vuelo a `Fixed Wing UAS` o `Rotary Wing UAS` usando Config.yaml."""
    candidates = [
        row.get("model_norm"),
        row.get("model_raw"),
        row.get("drone_key"),
        row.get("source_file"),
    ]
    text = " ".join(str(c).lower() for c in candidates if pd.notna(c))
    # Ordenar por longitud descendente para evitar colisiones de subcadenas
    for token in sorted(model_types.keys(), key=len, reverse=True):
        if token in text:
            raw_type = model_types[token].lower()
            if "fixed" in raw_type:
                return FIXED_WING_LABEL
            if "rotary" in raw_type or "multi" in raw_type:
                return ROTARY_WING_LABEL
    return UNKNOWN_LABEL


# ---------------------------------------------------------------------------
# Preprocesado cinemático desde (n, e, u, ts_ms) y filtrado de vuelos en tierra
# ---------------------------------------------------------------------------

def _prep_raw_track(df_flight: pd.DataFrame) -> pd.DataFrame:
    df = df_flight[["ts_ms", "n", "e", "u"]].dropna().copy()
    if df.empty:
        return df
    df = df.sort_values("ts_ms")
    df = df.groupby("ts_ms", as_index=False)[["n", "e", "u"]].mean()
    df["t_s"] = (df["ts_ms"].astype(np.float64) - float(df["ts_ms"].iloc[0])) / 1000.0
    return df.reset_index(drop=True)


def _quick_speeds(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Velocidades horizontal y vertical crudas para filtrado de tierra/tramos."""
    n = len(df)
    if n < 2:
        return np.zeros(n), np.zeros(n)
    t = df["t_s"].to_numpy(dtype=np.float64)
    dt = np.diff(t)
    valid = (dt > 0.05) & (dt <= 5.0)
    dn = np.diff(df["n"].to_numpy(dtype=np.float64))
    de = np.diff(df["e"].to_numpy(dtype=np.float64))
    du = np.diff(df["u"].to_numpy(dtype=np.float64))

    vh_step = np.where(valid, np.hypot(dn, de) / np.where(valid, dt, 1.0), 0.0)
    vz_step = np.where(valid, du / np.where(valid, dt, 1.0), 0.0)
    vh = np.concatenate([[vh_step[0]], vh_step])
    vz = np.concatenate([[vz_step[0]], vz_step])
    return vh, vz


def filter_and_trim_airborne(
    df_track: pd.DataFrame,
    cfg: ClassifierConfig,
) -> tuple[pd.DataFrame | None, str]:
    """Descarta vuelos en tierra y recorta tiempos muertos antes/después del vuelo."""
    if len(df_track) < 5:
        return None, "muy pocos puntos"

    n_arr = df_track["n"].to_numpy(dtype=np.float64)
    e_arr = df_track["e"].to_numpy(dtype=np.float64)
    u_arr = df_track["u"].to_numpy(dtype=np.float64)
    vh, vz = _quick_speeds(df_track)

    u_span = float(np.percentile(u_arr, 99) - np.percentile(u_arr, 1))
    max_disp = float(np.max(np.hypot(n_arr - n_arr[0], e_arr - e_arr[0])))
    vh_p95 = float(np.percentile(vh, 95))

    is_grounded = (
        (u_span < cfg.min_flight_u_span and max_disp < cfg.min_flight_disp)
        or (u_span < cfg.min_flight_u_span and vh_p95 < cfg.min_flight_vh_p95)
    )
    if is_grounded:
        return (
            None,
            f"en tierra (u_span={u_span:.1f}m, disp={max_disp:.1f}m, vh_p95={vh_p95:.1f}m/s)",
        )

    # Recorte de tramos estáticos iniciales y finales sin tocar el hover en altura
    u_base = float(np.percentile(u_arr, 5))
    active = ((u_arr - u_base) > 8.0) | (vh > 2.5) | (np.abs(vz) > 1.0)
    active_idx = np.flatnonzero(active)
    if len(active_idx) < 5:
        return None, "sin tramo aéreo suficiente tras recorte"

    start_i = max(0, int(active_idx[0]) - 2)
    end_i = min(len(df_track) - 1, int(active_idx[-1]) + 2)
    trimmed = df_track.iloc[start_i : end_i + 1].reset_index(drop=True)
    return trimmed, "ok"


def _resample_and_differentiate(
    seg: pd.DataFrame,
    dt: float = 1.0,
) -> pd.DataFrame | None:
    """Remuestrea un tramo continuo a paso `dt` y calcula derivadas cinemáticas."""
    t_raw = seg["t_s"].to_numpy(dtype=np.float64)
    duration = float(t_raw[-1] - t_raw[0])
    if len(seg) < 3 or duration < 2.0 * dt:
        return None

    t_grid = np.arange(t_raw[0], t_raw[-1] + 1e-9, dt)
    if len(t_grid) < 3:
        return None

    n_g = np.interp(t_grid, t_raw, seg["n"].to_numpy(dtype=np.float64))
    e_g = np.interp(t_grid, t_raw, seg["e"].to_numpy(dtype=np.float64))
    u_g = np.interp(t_grid, t_raw, seg["u"].to_numpy(dtype=np.float64))

    # Suavizado ligero para atenuar jitter de posición antes de derivar
    if len(t_grid) >= 5:
        n_s = savgol_filter(n_g, window_length=5, polyorder=2)
        e_s = savgol_filter(e_g, window_length=5, polyorder=2)
        u_s = savgol_filter(u_g, window_length=5, polyorder=2)
    else:
        n_s, e_s, u_s = n_g, e_g, u_g

    vn = np.gradient(n_s, dt)
    ve = np.gradient(e_s, dt)
    vu = np.gradient(u_s, dt)
    vh = np.hypot(vn, ve)

    an = np.gradient(vn, dt)
    ae = np.gradient(ve, dt)
    ah = np.hypot(an, ae)

    vh_safe = np.maximum(vh, 1e-6)
    a_tan = (ve * ae + vn * an) / vh_safe
    a_lat = (ve * an - vn * ae) / vh_safe

    # Curvatura planar: kappa = |a_lat| / v_h^2 (1/m), acotada a 1.0 (R >= 1 m)
    curvature = np.clip(np.abs(a_lat) / np.maximum(vh**2, 1e-4), 0.0, 1.0)

    heading = np.unwrap(np.arctan2(ve, vn))
    yaw_rate = np.gradient(heading, dt)

    climb_angle_deg = np.degrees(np.arctan2(np.abs(vu), vh))

    return pd.DataFrame(
        {
            "t_s": t_grid,
            "n": n_s,
            "e": e_s,
            "u": u_s,
            "vh": vh,
            "vu": vu,
            "ah": ah,
            "a_tan": a_tan,
            "a_lat": a_lat,
            "curvature": curvature,
            "yaw_rate": yaw_rate,
            "climb_angle_deg": climb_angle_deg,
        }
    )


def _compute_window_features(win: pd.DataFrame, dt: float) -> dict[str, float]:
    """Calcula el vector de features físicas sobre una ventana cinemática."""
    vh = win["vh"].to_numpy(dtype=np.float64)
    vu = win["vu"].to_numpy(dtype=np.float64)
    u = win["u"].to_numpy(dtype=np.float64)
    ah = win["ah"].to_numpy(dtype=np.float64)
    a_tan = win["a_tan"].to_numpy(dtype=np.float64)
    a_lat = win["a_lat"].to_numpy(dtype=np.float64)
    curv = win["curvature"].to_numpy(dtype=np.float64)
    yaw_r = win["yaw_rate"].to_numpy(dtype=np.float64)
    climb_deg = win["climb_angle_deg"].to_numpy(dtype=np.float64)

    n_arr = win["n"].to_numpy(dtype=np.float64)
    e_arr = win["e"].to_numpy(dtype=np.float64)
    path_len = float(np.sum(np.hypot(np.diff(n_arr), np.diff(e_arr))))
    net_disp = float(np.hypot(n_arr[-1] - n_arr[0], e_arr[-1] - e_arr[0]))
    straightness = net_disp / (path_len + 1e-3)

    # Puntos en movimiento real para que el ruido de rumbo en hover no distorsione giros
    moving = vh >= 2.0
    if np.sum(moving) >= 3:
        curv_m = curv[moving]
        yaw_m = yaw_r[moving]
        abs_yaw_m = np.abs(yaw_m)

        curvature_p50 = float(np.percentile(curv_m, 50))
        curvature_p90 = float(np.percentile(curv_m, 90))
        abs_yaw_rate_p50 = float(np.percentile(abs_yaw_m, 50))
        abs_yaw_rate_p90 = float(np.percentile(abs_yaw_m, 90))

        # Radio de giro (log10) sobre puntos donde efectivamente hay giro
        turning = moving & (curv > 1e-4)
        if np.sum(turning) >= 3:
            radii = np.clip(1.0 / curv[turning], 1.0, 500.0)
            log_turn_radius_p25 = float(np.log10(np.percentile(radii, 25)))
        else:
            log_turn_radius_p25 = float(np.log10(500.0))

        # Consistencia de giro (~1.0 en órbita/espiral sostenida, bajo en zig-zag)
        dpsi = yaw_m * dt
        turn_consistency = float(np.abs(np.sum(dpsi)) / (np.sum(np.abs(dpsi)) + 1e-3))

        # Ala fija acelera sobre todo de forma centrípeta al virar; multirrotor frena/acelera tangencialmente
        mean_lat = float(np.mean(np.abs(a_lat[moving])))
        mean_tan = float(np.mean(np.abs(a_tan[moving])))
        centripetal_ratio = mean_lat / (mean_lat + mean_tan + 1e-3)
    else:
        curvature_p50 = np.nan
        curvature_p90 = np.nan
        abs_yaw_rate_p50 = 0.0
        abs_yaw_rate_p90 = 0.0
        log_turn_radius_p25 = np.nan
        turn_consistency = 0.0
        centripetal_ratio = np.nan

    # Patrones de ascenso/descenso: helicoidal (ala fija) vs vertical/lineal (multirrotor)
    vertical_climb_frac = float(np.mean((np.abs(vu) > 0.8) & (vh < 3.0)))
    helical_climb_frac = float(
        np.mean((np.abs(vu) > 0.4) & (vh > 6.0) & (np.abs(yaw_r) > 0.04))
    )

    vh_mean = float(np.mean(vh))
    vh_std = float(np.std(vh))

    return {
        "vh_p10": float(np.percentile(vh, 10)),
        "vh_p50": float(np.percentile(vh, 50)),
        "vh_p95": float(np.percentile(vh, 95)),
        "vh_cv": vh_std / (vh_mean + 0.1),
        "hover_frac": float(np.mean(vh < 1.5)),
        "slow_frac": float(np.mean(vh < 5.0)),
        "vz_abs_p90": float(np.percentile(np.abs(vu), 90)),
        "vz_std": float(np.std(vu)),
        "climb_angle_abs_p90": float(np.percentile(climb_deg, 90)),
        "vertical_climb_frac": vertical_climb_frac,
        "helical_climb_frac": helical_climb_frac,
        "ah_p90": float(np.percentile(ah, 90)),
        "centripetal_ratio": centripetal_ratio,
        "curvature_p50": curvature_p50,
        "curvature_p90": curvature_p90,
        "log_turn_radius_p25": log_turn_radius_p25,
        "abs_yaw_rate_p50": abs_yaw_rate_p50,
        "abs_yaw_rate_p90": abs_yaw_rate_p90,
        "turn_consistency": turn_consistency,
        "straightness": straightness,
        "u_median": float(np.median(u)),
        "u_iqr": float(np.percentile(u, 75) - np.percentile(u, 25)),
    }


def extract_windows_for_flight(
    df_airborne: pd.DataFrame,
    cfg: ClassifierConfig,
) -> list[dict[str, float]]:
    """Trocea el vuelo aéreo en tramos continuos y extrae ventanas de 30 s."""
    t_s = df_airborne["t_s"].to_numpy(dtype=np.float64)
    split_points = np.flatnonzero(np.diff(t_s) > cfg.max_gap_sec) + 1
    segments = np.split(df_airborne, split_points)

    win_len = max(3, int(round(cfg.window_sec / cfg.resample_dt)))
    stride = max(1, int(round(cfg.stride_sec / cfg.resample_dt)))
    min_len = max(3, int(round(cfg.min_window_sec / cfg.resample_dt)))

    windows: list[dict[str, float]] = []
    for seg in segments:
        kin = _resample_and_differentiate(seg, dt=cfg.resample_dt)
        if kin is None or len(kin) < min_len:
            continue

        n_pts = len(kin)
        if n_pts <= win_len:
            windows.append(_compute_window_features(kin, cfg.resample_dt))
            continue

        starts = list(range(0, n_pts - win_len + 1, stride))
        for s in starts:
            windows.append(_compute_window_features(kin.iloc[s : s + win_len], cfg.resample_dt))

        # Aprovechar cola final si queda un tramo significativo (>= min_window_sec)
        last_end = starts[-1] + win_len
        if (n_pts - last_end) >= min_len:
            windows.append(_compute_window_features(kin.iloc[n_pts - win_len :], cfg.resample_dt))

    return windows


def build_window_dataset(
    gt_df: pd.DataFrame,
    model_types: dict[str, str],
    cfg: ClassifierConfig,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Construye el dataset de ventanas (30 s) y el registro de vuelos descartados."""
    df = gt_df.copy()
    if "flight_id" not in df.columns:
        raise ValueError("El parquet de entrada no contiene la columna `flight_id`.")
    if "drone_key" in df.columns:
        df["flight_id"] = df["flight_id"].fillna(df["drone_key"])

    rows: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for flight_id, grp in df.groupby("flight_id", sort=False):
        first = grp.iloc[0]
        label = map_flight_to_wing_class(first, model_types)
        model_display = str(first.get("model_norm") or first.get("model_raw") or "?")
        scenario = first.get("scenario", "?")

        if label not in (FIXED_WING_LABEL, ROTARY_WING_LABEL):
            dropped.append(
                {
                    "flight_id": str(flight_id),
                    "scenario": scenario,
                    "model": model_display,
                    "reason": f"clase no mapeada ({label})",
                }
            )
            continue

        raw_track = _prep_raw_track(grp)
        airborne, reason = filter_and_trim_airborne(raw_track, cfg)
        if airborne is None:
            dropped.append(
                {
                    "flight_id": str(flight_id),
                    "scenario": scenario,
                    "model": model_display,
                    "reason": reason,
                }
            )
            continue

        win_feats = extract_windows_for_flight(airborne, cfg)
        if not win_feats:
            dropped.append(
                {
                    "flight_id": str(flight_id),
                    "scenario": scenario,
                    "model": model_display,
                    "reason": f"{NOT_APPLICABLE_LABEL} (duración < {cfg.min_window_sec:.0f}s)",
                }
            )
            continue

        dur_min = float((airborne["t_s"].iloc[-1] - airborne["t_s"].iloc[0]) / 60.0)
        for idx, feats in enumerate(win_feats):
            rows.append(
                {
                    "flight_id": str(flight_id),
                    "scenario": scenario,
                    "model": model_display,
                    "dur_min": dur_min,
                    "window_idx": idx,
                    "label": label,
                    **feats,
                }
            )

    return pd.DataFrame(rows), dropped


# ---------------------------------------------------------------------------
# Modelo, ponderación por vuelo y evaluación Leave-One-Flight-Out
# ---------------------------------------------------------------------------

def _make_pipeline(cfg: ClassifierConfig) -> Pipeline:
    if cfg.model_name == "logreg":
        clf = LogisticRegression(
            C=cfg.logreg_c,
            solver="lbfgs",
            max_iter=2000,
            random_state=42,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("clf", clf),
            ]
        )
    if cfg.model_name == "extratrees":
        clf = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=5,
            random_state=42,
        )
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", clf),
            ]
        )
    raise ValueError(f"Modelo no soportado: {cfg.model_name}. Usa 'logreg' o 'extratrees'.")


def _balanced_flight_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Asigna igual peso total a cada vuelo y a cada clase en el train fold.

    La suma de pesos se escala al número de vuelos del fold (tamaño muestral
    efectivo) para que la regularización L2 de LogisticRegression sea coherente.
    """
    weights = np.zeros(len(y), dtype=np.float64)
    classes = np.unique(y)
    for cls in classes:
        cls_mask = y == cls
        cls_flights = np.unique(groups[cls_mask])
        w_flight = 1.0 / max(len(cls_flights), 1)
        for fid in cls_flights:
            f_mask = cls_mask & (groups == fid)
            weights[f_mask] = w_flight / max(int(np.sum(f_mask)), 1)

    n_flights = len(np.unique(groups))
    total = float(np.sum(weights))
    if total > 0:
        weights *= n_flights / total
    return weights


def run_lofo_evaluation(
    win_df: pd.DataFrame,
    cfg: ClassifierConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, float]]]:
    """Ejecuta validación Leave-One-Flight-Out sobre `flight_id`."""
    feature_cols = list(KINEMATIC_FEATURES) + (list(ALTITUDE_FEATURES) if cfg.use_altitude else [])
    X = win_df[feature_cols].to_numpy(dtype=np.float64)
    y = (win_df["label"] == FIXED_WING_LABEL).astype(int).to_numpy()
    groups = win_df["flight_id"].to_numpy()

    logo = LeaveOneGroupOut()
    oof_prob_fw = np.zeros(len(win_df), dtype=np.float64)

    for train_idx, test_idx in logo.split(X, y, groups):
        pipe = _make_pipeline(cfg)
        w_train = _balanced_flight_weights(y[train_idx], groups[train_idx])
        pipe.fit(X[train_idx], y[train_idx], clf__sample_weight=w_train)
        oof_prob_fw[test_idx] = pipe.predict_proba(X[test_idx])[:, 1]

    win_results = win_df[["flight_id", "scenario", "model", "dur_min", "window_idx", "label"]].copy()
    win_results["y_true"] = y
    win_results["p_fw"] = oof_prob_fw
    win_results["y_pred"] = (oof_prob_fw >= 0.5).astype(int)
    win_results["pred_label"] = np.where(
        win_results["y_pred"] == 1, FIXED_WING_LABEL, ROTARY_WING_LABEL
    )

    # Agregación a nivel de vuelo (media de probabilidad de sus ventanas de 30 s)
    flight_rows: list[dict[str, Any]] = []
    for fid, grp in win_results.groupby("flight_id", sort=False):
        p_fw_mean = float(grp["p_fw"].mean())
        y_true_f = int(grp["y_true"].iloc[0])
        y_pred_f = int(p_fw_mean >= 0.5)
        flight_rows.append(
            {
                "flight_id": fid,
                "scenario": grp["scenario"].iloc[0],
                "model": grp["model"].iloc[0],
                "dur_min": float(grp["dur_min"].iloc[0]),
                "n_windows": len(grp),
                "y_true": y_true_f,
                "y_pred": y_pred_f,
                "true_label": grp["label"].iloc[0],
                "pred_label": FIXED_WING_LABEL if y_pred_f == 1 else ROTARY_WING_LABEL,
                "p_fw": p_fw_mean,
                "win_acc": float(np.mean(grp["y_pred"] == grp["y_true"])),
                "ok": y_true_f == y_pred_f,
            }
        )
    flight_results = pd.DataFrame(flight_rows)

    # Ajuste final sobre todos los vuelos solo para inspeccionar importancia de features
    full_pipe = _make_pipeline(cfg)
    w_all = _balanced_flight_weights(y, groups)
    full_pipe.fit(X, y, clf__sample_weight=w_all)
    clf = full_pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        importances = list(zip(feature_cols, clf.coef_[0].tolist()))
        importances.sort(key=lambda item: abs(item[1]), reverse=True)
    elif hasattr(clf, "feature_importances_"):
        importances = list(zip(feature_cols, clf.feature_importances_.tolist()))
        importances.sort(key=lambda item: item[1], reverse=True)
    else:
        importances = []

    return win_results, flight_results, importances


# ---------------------------------------------------------------------------
# Modelo final persistido y sidecar `reports/classification.parquet`
# ---------------------------------------------------------------------------

DEFAULT_WING_OPTIONS: dict[str, Any] = {
    "model_path": "models/wing_classifier.joblib",
    "retrain": True,
    "use_altitude": False,
    "threshold": 0.5,
    "aggregate": "mean",
    "window_sec": 30.0,
    "stride_sec": 30.0,
    "min_window_sec": 12.0,
    "resample_dt": 1.0,
    "max_gap_sec": 10.0,
    "model_name": "logreg",
    "logreg_c": 0.5,
}


def wing_options(cfg: Any) -> dict[str, Any]:
    """Lee el bloque `classification.wing` de `config.yaml` con defaults."""
    section = (cfg.data.get("classification") or {}).get("wing") or {}
    return {**DEFAULT_WING_OPTIONS, **section}


def classifier_config_from_options(
    gt_path: Path,
    config_path: Path | None,
    options: dict[str, Any],
) -> ClassifierConfig:
    return ClassifierConfig(
        gt_path=gt_path,
        config_path=config_path,
        window_sec=float(options["window_sec"]),
        stride_sec=float(options["stride_sec"]),
        min_window_sec=float(options["min_window_sec"]),
        resample_dt=float(options["resample_dt"]),
        max_gap_sec=float(options["max_gap_sec"]),
        model_name=str(options["model_name"]),
        logreg_c=float(options["logreg_c"]),
        use_altitude=bool(options["use_altitude"]),
    )


def feature_columns(use_altitude: bool) -> list[str]:
    return list(KINEMATIC_FEATURES) + (list(ALTITUDE_FEATURES) if use_altitude else [])


def train_final_model(
    gt_df: pd.DataFrame,
    cfg: ClassifierConfig,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Ajusta el modelo final sobre todos los vuelos de `gt_df` (solo `test`)."""
    if "split" in gt_df.columns:
        gt_df = gt_df[gt_df["split"] == "test"]
    model_types = load_model_types(cfg.config_path)
    win_df, dropped = build_window_dataset(gt_df, model_types, cfg)
    if win_df.empty or win_df["label"].nunique() < 2:
        raise RuntimeError("No hay suficientes vuelos de `test` para entrenar el modelo de ala.")

    columns = feature_columns(cfg.use_altitude)
    X = win_df[columns].to_numpy(dtype=np.float64)
    y = (win_df["label"] == FIXED_WING_LABEL).astype(int).to_numpy()
    groups = win_df["flight_id"].to_numpy()

    pipe = _make_pipeline(cfg)
    weights = _balanced_flight_weights(y, groups)
    pipe.fit(X, y, clf__sample_weight=weights)

    payload = {
        "pipeline": pipe,
        "feature_names": columns,
        "use_altitude": cfg.use_altitude,
        "model_name": cfg.model_name,
        "trained_windows": int(len(win_df)),
        "trained_flights": int(win_df["flight_id"].nunique()),
        "trained_fixed_flights": int(win_df.loc[win_df["label"] == FIXED_WING_LABEL, "flight_id"].nunique()),
        "trained_rotary_flights": int(win_df.loc[win_df["label"] == ROTARY_WING_LABEL, "flight_id"].nunique()),
    }
    return payload, win_df, dropped


def save_model(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)


def load_model(path: Path) -> dict[str, Any]:
    return joblib.load(path)


def extract_track_windows(tracks: pd.DataFrame, cfg: ClassifierConfig) -> pd.DataFrame:
    """Extrae ventanas cinemáticas por `(split_group, track_id)` desde `tracks.parquet`."""
    rows: list[dict[str, Any]] = []
    for (split_group, track_id), group in tracks.groupby(
        ["split_group", "track_id"], sort=False
    ):
        raw = _prep_raw_track(group)
        if raw.empty:
            continue
        airborne, _reason = filter_and_trim_airborne(raw, cfg)
        if airborne is None:
            continue
        for feats in extract_windows_for_flight(airborne, cfg):
            rows.append(
                {
                    "split_group": split_group,
                    "track_id": track_id,
                    **feats,
                }
            )
    return pd.DataFrame(rows)


def predict_track_classes(
    tracks: pd.DataFrame,
    payload: dict[str, Any],
    cfg: ClassifierConfig,
    threshold: float = 0.5,
    aggregate: str = "mean",
) -> pd.DataFrame:
    """Predice la clase de ala por track y agrega sus ventanas."""
    base = (
        tracks[["split_group", "track_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    windows = extract_track_windows(tracks, cfg)
    if windows.empty:
        base["classification"] = UNKNOWN_LABEL
        base["classification_confidence"] = 0.0
        base["n_windows"] = 0
        base["p_fw"] = np.nan
        return base

    columns = list(payload["feature_names"])
    pipe = payload["pipeline"]
    windows = windows.copy()
    windows["p_fw"] = pipe.predict_proba(
        windows[columns].to_numpy(dtype=np.float64)
    )[:, 1]

    grouped = windows.groupby(["split_group", "track_id"], sort=False)["p_fw"]
    aggregated = grouped.agg(aggregate).rename("p_fw").reset_index()
    counts = grouped.size().rename("n_windows").reset_index()

    merged = (
        base.merge(aggregated, on=["split_group", "track_id"], how="left")
        .merge(counts, on=["split_group", "track_id"], how="left")
    )
    p_fw = merged["p_fw"].to_numpy(dtype=np.float64)
    is_fixed = p_fw >= threshold
    merged["classification"] = np.where(is_fixed, FIXED_WING_LABEL, ROTARY_WING_LABEL)
    merged["classification_confidence"] = np.where(is_fixed, p_fw, 1.0 - p_fw)
    no_prediction = ~np.isfinite(p_fw)
    merged.loc[no_prediction, "classification"] = UNKNOWN_LABEL
    merged.loc[no_prediction, "classification_confidence"] = 0.0
    merged["n_windows"] = merged["n_windows"].fillna(0).astype(int)
    return merged[
        [
            "split_group",
            "track_id",
            "classification",
            "classification_confidence",
            "n_windows",
            "p_fw",
        ]
    ]


def run_classification(cfg: Any) -> dict[str, Any]:
    """Entrena/carga el modelo de ala y escribe `reports/classification.parquet`."""
    options = wing_options(cfg)
    if not bool(options.get("enabled", True)):
        return {"enabled": False, "output": None}
    gt_path = cfg.interim / "ground_truth.parquet"
    tracks_path = cfg.reports / "tracks.parquet"
    model_path = Path(str(options["model_path"]))
    if not model_path.is_absolute():
        model_path = cfg.root / model_path

    classifier_cfg = classifier_config_from_options(gt_path, cfg.path, options)

    if not bool(options["retrain"]) and model_path.exists():
        payload = load_model(model_path)
        trained = {"loaded": str(model_path)}
    else:
        gt_df = pd.read_parquet(gt_path)
        payload, win_df, dropped = train_final_model(gt_df, classifier_cfg)
        save_model(payload, model_path)
        trained = {
            "model": str(model_path),
            "windows": int(len(win_df)),
            "flights": int(win_df["flight_id"].nunique()),
            "fixed_flights": int(win_df.loc[win_df["label"] == FIXED_WING_LABEL, "flight_id"].nunique()),
            "rotary_flights": int(win_df.loc[win_df["label"] == ROTARY_WING_LABEL, "flight_id"].nunique()),
            "dropped_flights": int(len(dropped)),
        }

    tracks = pd.read_parquet(tracks_path)
    sidecar = predict_track_classes(
        tracks,
        payload,
        classifier_cfg,
        threshold=float(options["threshold"]),
        aggregate=str(options["aggregate"]),
    )
    output = cfg.reports / "classification.parquet"
    sidecar.to_parquet(output, index=False)

    n_tracks = int(len(sidecar))
    counts = sidecar["classification"].value_counts().to_dict()
    return {
        "output": str(output),
        "trained": trained,
        "tracks": n_tracks,
        "classification": {
            "fixed": int(counts.get(FIXED_WING_LABEL, 0)),
            "rotary": int(counts.get(ROTARY_WING_LABEL, 0)),
            "unknown": int(counts.get(UNKNOWN_LABEL, 0)),
        },
        "tracks_with_windows": int((sidecar["n_windows"] > 0).sum()),
    }


# ---------------------------------------------------------------------------
# Reporte por consola
# ---------------------------------------------------------------------------

def _format_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return (
        "                       Pred Rotary   Pred Fixed\n"
        f"  Real Rotary Wing UAS      {cm[0, 0]:>5d}        {cm[0, 1]:>5d}\n"
        f"  Real Fixed Wing UAS       {cm[1, 0]:>5d}        {cm[1, 1]:>5d}"
    )


def _print_metrics_block(title: str, y_true: np.ndarray, y_pred: np.ndarray, p_fw: np.ndarray) -> None:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_true, p_fw)
        auc_str = f"{auc:.4f}"
    except ValueError:
        auc_str = "N/A"

    print(f"\n=== {title} (n={len(y_true)}) ===")
    print(
        f"Accuracy: {acc:.4f} | Balanced Acc: {bal_acc:.4f} | "
        f"Macro-F1: {f1_mac:.4f} | ROC-AUC: {auc_str}"
    )
    print("\nMatriz de confusión:")
    print(_format_confusion(y_true, y_pred))
    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[ROTARY_WING_LABEL, FIXED_WING_LABEL],
            digits=4,
            zero_division=0,
        ).rstrip()
    )


def print_console_report(
    win_results: pd.DataFrame,
    flight_results: pd.DataFrame,
    dropped: list[dict[str, Any]],
    importances: list[tuple[str, float]],
    cfg: ClassifierConfig,
) -> None:
    n_fw_flights = int((flight_results["y_true"] == 1).sum())
    n_rw_flights = int((flight_results["y_true"] == 0).sum())
    n_fw_win = int((win_results["y_true"] == 1).sum())
    n_rw_win = int((win_results["y_true"] == 0).sum())

    print("=" * 78)
    print("REPORTE DE CLASIFICACIÓN DE TIPO DE ALA (Leave-One-Flight-Out)")
    print("=" * 78)
    print(f"Entrada GT      : {cfg.gt_path}")
    print(
        f"Modelo          : {cfg.model_name} "
        f"(C={cfg.logreg_c} | altitud={'sí' if cfg.use_altitude else 'no'})"
    )
    print(
        f"Ventanas        : {cfg.window_sec:.0f}s (stride={cfg.stride_sec:.0f}s, "
        f"min={cfg.min_window_sec:.0f}s, dt={cfg.resample_dt:.1f}s)"
    )
    print(
        f"Vuelos válidos  : {len(flight_results)} "
        f"({FIXED_WING_LABEL}: {n_fw_flights}, {ROTARY_WING_LABEL}: {n_rw_flights})"
    )
    print(
        f"Ventanas útiles : {len(win_results)} "
        f"({FIXED_WING_LABEL}: {n_fw_win}, {ROTARY_WING_LABEL}: {n_rw_win})"
    )
    print(f"Vuelos filtrados: {len(dropped)}")
    for item in dropped:
        print(
            f"  - [S{item['scenario']}] {item['model']:<16} "
            f"({item['flight_id'][:8]}) -> {item['reason']}"
        )

    _print_metrics_block(
        "MÉTRICAS A NIVEL DE VUELO (agregación de ventanas por flight_id)",
        flight_results["y_true"].to_numpy(),
        flight_results["y_pred"].to_numpy(),
        flight_results["p_fw"].to_numpy(),
    )

    _print_metrics_block(
        "MÉTRICAS A NIVEL DE VENTANA (30 s independientes)",
        win_results["y_true"].to_numpy(),
        win_results["y_pred"].to_numpy(),
        win_results["p_fw"].to_numpy(),
    )

    print("\n=== DESGLOSE POR VUELO (LOFO) ===")
    header = (
        f"{'Esc':<4} {'Modelo':<16} {'Flight':<10} {'Min':>5} {'Win':>4} "
        f"{'Real':<10} {'Pred':<10} {'P(FW)':>6} {'WinAcc':>7} {'Res':<4}"
    )
    print(header)
    print("-" * len(header))
    for _, r in flight_results.sort_values(["scenario", "true_label", "model"]).iterrows():
        real_short = "Fixed" if r["y_true"] == 1 else "Rotary"
        pred_short = "Fixed" if r["y_pred"] == 1 else "Rotary"
        status = "OK" if r["ok"] else "MISS"
        print(
            f"S{str(r['scenario']):<3} {str(r['model'])[:16]:<16} {str(r['flight_id'])[:8]:<10} "
            f"{r['dur_min']:>5.1f} {int(r['n_windows']):>4d} "
            f"{real_short:<10} {pred_short:<10} {r['p_fw']:>6.3f} "
            f"{r['win_acc']*100:>6.1f}% {status:<4}"
        )

    if importances:
        print("\n=== TOP FEATURES (modelo completo; + => Fixed Wing, - => Rotary Wing) ===")
        for name, score in importances[:10]:
            print(f"  {name:<24} {score:+.4f}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Entrypoint CLI
# ---------------------------------------------------------------------------

def run_classify(cfg: ClassifierConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    gt_df = pd.read_parquet(cfg.gt_path)
    model_types = load_model_types(cfg.config_path)
    win_df, dropped = build_window_dataset(gt_df, model_types, cfg)
    if win_df.empty or win_df["flight_id"].nunique() < 2:
        raise RuntimeError("No hay suficientes vuelos válidos tras el filtrado para ejecutar LOFO.")
    win_results, flight_results, importances = run_lofo_evaluation(win_df, cfg)
    print_console_report(win_results, flight_results, dropped, importances, cfg)
    return win_results, flight_results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrena y valida (LOFO) el clasificador de tipo de ala sobre ground truth."
    )
    parser.add_argument(
        "--gt",
        type=Path,
        default=Path("data/interim/ground_truth.parquet"),
        help="Ruta al parquet de ground truth.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Ruta a config.yaml con el bloque `model_types`.",
    )
    parser.add_argument("--window-sec", type=float, default=30.0, help="Duración de ventana (s).")
    parser.add_argument("--stride-sec", type=float, default=30.0, help="Paso entre ventanas (s).")
    parser.add_argument(
        "--model",
        choices=("logreg", "extratrees"),
        default="logreg",
        help="Clasificador ligero a usar (default: logreg).",
    )
    parser.add_argument("--c", type=float, default=0.5, help="Regularización C para LogReg.")
    parser.add_argument(
        "--no-altitude",
        action="store_true",
        help="Excluye `u_median` y `u_iqr` para evaluar usando solo dinámica pura.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = ClassifierConfig(
        gt_path=args.gt,
        config_path=args.config,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        model_name=args.model,
        logreg_c=args.c,
        use_altitude=not args.no_altitude,
    )
    run_classify(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

run_wing_classification = run_classification
