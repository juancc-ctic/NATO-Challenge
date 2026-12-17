"""Normalización de seriales, lectura de lista de amigos e identificación de tracks.

Mantiene las utilidades base de normalización/match y añade el pipeline de
identificación por votación sobre `sensor_serial_hint` que exporta el sidecar
`reports/identification.parquet`.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

FRIENDLY_LABEL = "Friendly"
HOSTILE_LABEL = "Hostile"
UNKNOWN_LABEL = "Unknown"
NON_DRONE_CLASS = "Non-drone"

_SENSOR_COL_CANDIDATES = (
    "sensor_serial_source",
    "serial_sensor_type",
    "sensor_family",
    "sensor_type",
    "sensor_types",
    "sensors",
)
_RF_CYBER_TOKENS = ("rf", "cyber")


# ---------------------------------------------------------------------------
# Utilidades base existentes (sin cambios de contrato)
# ---------------------------------------------------------------------------

def normalize_serial(value: Any) -> str | None:
    """Normaliza un serial para compararlo sin mayúsculas ni espacios."""
    if value is None:
        return None
    text = str(value).strip().strip('"').strip("'")
    if not text or text.lower() in {"nan", "none", "null", "unknown", "not applicable", "n/a"}:
        return None
    text = re.sub(r"\s+", "", text)
    return text.upper()


def looks_like_serial(value: Any) -> bool:
    serial = normalize_serial(value)
    if serial is None:
        return False
    if len(serial) < 8 or len(serial) > 40:
        return False
    if any(char in serial for char in ".:/=+-"):
        return False
    if not re.fullmatch(r"[A-Z0-9]+", serial):
        return False
    if serial.isdigit():
        return len(serial) >= 12
    if any(token in serial for token in ("OCUSYNC", "LIGHTBRIDGE", "WIFIBROADCAST", "ANALOG", "CROSSFIRE", "ELRS")):
        return False
    return True


def _normalize_header(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def load_friendly_serials(path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    """Lee la lista Excel de amigos y devuelve seriales y registros."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    serials: set[str] = set()
    records: list[dict[str, Any]] = []
    for sheet in workbook.worksheets:
        rows = sheet.iter_rows(values_only=True)
        try:
            header_row = next(rows)
        except StopIteration:
            continue
        header = [_normalize_header(value) for value in header_row]
        for index, row in enumerate(rows):
            values = dict(zip(header, row))
            manufacturer = values.get("manufacturer")
            serial_raw = values.get("serial number") or values.get("serial") or values.get("serialnumber")
            serial_norm = normalize_serial(serial_raw)
            if serial_norm is None:
                continue
            serials.add(serial_norm)
            records.append(
                {
                    "manufacturer": str(manufacturer).strip() if manufacturer is not None else None,
                    "serial_raw": str(serial_raw).strip() if serial_raw is not None else None,
                    "serial_norm": serial_norm,
                    "raw_index": index,
                }
            )
    workbook.close()
    return serials, records


def match_friendly(serial: Any, friendly_serials: set[str]) -> bool:
    """Indica si el serial está en la lista de amigos."""
    normalized = normalize_serial(serial)
    return normalized is not None and normalized in friendly_serials


# ---------------------------------------------------------------------------
# Pipeline de identificación de tracks (reports/identification.parquet)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IdentifyConfig:
    classification_path: Path
    tracks_path: Path
    friendly_path: Path
    output_path: Path
    serial_col: str = "sensor_serial_hint"
    min_votes: int = 2
    min_majority_ratio: float = 0.5
    overlap_margin_ms: int = 10_000
    min_suffix_len: int = 10
    eval_only: bool = True


def _load_friendly_by_group(
    friendly_path: Path,
    eval_only: bool = True,
) -> dict[str, set[str]]:
    """Carga `friendly_uas.parquet` y devuelve `{split_group: {serial_norm, ...}}`."""
    df = pd.read_parquet(friendly_path)
    if df.empty:
        return {}
    if eval_only and "split" in df.columns:
        df = df[df["split"].astype(str).str.lower() == "eval"]

    serial_col = "serial_norm" if "serial_norm" in df.columns else "serial_raw"
    by_group: dict[str, set[str]] = {}
    for group, grp in df.groupby("split_group", sort=False):
        serials = {
            s
            for s in (normalize_serial(v) for v in grp[serial_col].dropna())
            if s is not None
        }
        by_group[str(group)] = serials
    return by_group


def _extract_serial_tokens(value: Any) -> list[str]:
    """Extrae uno o varios seriales normalizados desde un valor escalar, lista o delimitado."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        tokens: list[str] = []
        for item in value:
            tokens.extend(_extract_serial_tokens(item))
        return tokens
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    if not text:
        return []
    parts = re.split(r"[,;|]+", text) if any(sep in text for sep in ",;|") else [text]
    out: list[str] = []
    for part in parts:
        norm = normalize_serial(part)
        if norm is not None:
            out.append(norm)
    return out


def _is_valid_track_serial(serial: str, friendly_serials: set[str]) -> bool:
    """Valida que el token parece un serial real (o está en la lista de amigos)."""
    if serial in friendly_serials:
        return True
    if not looks_like_serial(serial):
        return False
    # Evita aceptar nombres de fabricante puramente alfabéticos (p. ej. ZALAAERO)
    return any(ch.isdigit() for ch in serial)


def _same_physical_serial(a: str, b: str, min_suffix_len: int = 10) -> bool:
    """Comprueba igualdad exacta o coincidencia por prefijo/sufijo Remote ID."""
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) < min_suffix_len:
        return False
    return longer.endswith(shorter)


def _canonicalize_serial(
    serial: str,
    friendly_serials: set[str],
    group_serials: set[str],
    min_suffix_len: int = 10,
) -> str:
    """Unifica variantes (con/sin prefijo) bajo una clave canónica."""
    if serial in friendly_serials:
        return serial
    for f_serial in sorted(friendly_serials, key=len):
        if _same_physical_serial(serial, f_serial, min_suffix_len):
            return f_serial
    # Si no es amigo, unificar con la variante sufijo más corta observada en el grupo
    matches = [
        cand
        for cand in group_serials
        if _same_physical_serial(serial, cand, min_suffix_len)
    ]
    return min(matches, key=lambda s: (len(s), s)) if matches else serial


def _filter_rf_cyber_rows(tracks: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Filtra filas de RF/Cyber si existe una columna de tipo de sensor compatible."""
    for col in _SENSOR_COL_CANDIDATES:
        if col not in tracks.columns:
            continue
        series = tracks[col].astype(str).str.lower()
        mask = series.apply(lambda txt: any(tok in txt for tok in _RF_CYBER_TOKENS))
        if mask.any():
            return tracks[mask], col
    return tracks, None


def _ensure_split_group(
    cls_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
) -> pd.DataFrame:
    """Garantiza la presencia de `split_group` y `track_id` en el DataFrame de clasificación."""
    df = cls_df.copy()
    if "track_id" not in df.columns:
        raise ValueError("`classification.parquet` debe contener la columna `track_id`.")

    if "split_group" not in df.columns:
        if "split_group" not in tracks_df.columns:
            raise ValueError("Ni `classification.parquet` ni `tracks.parquet` contienen `split_group`.")
        mapping = (
            tracks_df[["split_group", "track_id"]]
            .drop_duplicates()
            .groupby("track_id")["split_group"]
            .nunique()
        )
        ambiguous = mapping[mapping > 1]
        if not ambiguous.empty:
            raise ValueError(
                f"`classification.parquet` no trae `split_group` y hay {len(ambiguous)} "
                "`track_id` repetidos en varios `split_group`."
            )
        track_to_group = (
            tracks_df[["split_group", "track_id"]]
            .drop_duplicates(subset=["track_id"])
        )
        df = df.merge(track_to_group, on="track_id", how="left")

    df["split_group"] = df["split_group"].astype(str)
    df["track_id"] = df["track_id"].astype(str)
    return df.drop_duplicates(subset=["split_group", "track_id"], keep="last")


def _resolve_simultaneous_collisions(
    records: list[dict[str, Any]],
    overlap_margin_ms: int,
) -> int:
    """Evita que dos tracks simultáneos en el mismo `split_group` reclamen el mismo serial.

    Si hay solape temporal:
    - Gana el track con mayor número de votos (`serial_votes`) y el otro pasa a `Unknown`.
    - Si empatan en votos, ambos pasan a `Unknown` por duda.
    """
    by_group_serial: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        serial = rec["serial_resolved"]
        if serial is not None and rec["identity"] in (FRIENDLY_LABEL, HOSTILE_LABEL):
            key = (rec["split_group"], serial)
            by_group_serial.setdefault(key, []).append(rec)

    n_resolved_collisions = 0
    for _, claimants in by_group_serial.items():
        if len(claimants) < 2:
            continue

        # Ordenar por votos descendente y, luego, por duración/densidad de soporte
        ordered = sorted(
            claimants,
            key=lambda r: (r["serial_votes"], r["serial_vote_share"], -r["t_start_ms"]),
            reverse=True,
        )
        accepted: list[dict[str, Any]] = []
        for cand in ordered:
            overlapping = [
                acc
                for acc in accepted
                if (
                    cand["t_start_ms"] <= acc["t_end_ms"] + overlap_margin_ms
                    and acc["t_start_ms"] <= cand["t_end_ms"] + overlap_margin_ms
                )
            ]
            if not overlapping:
                accepted.append(cand)
                continue

            # Conflicto temporal con al menos un track ya aceptado para este mismo serial
            tie_with_winner = any(
                cand["serial_votes"] == acc["serial_votes"] for acc in overlapping
            )
            if tie_with_winner:
                for acc in overlapping:
                    if acc["serial_votes"] == cand["serial_votes"] and acc["identity"] != UNKNOWN_LABEL:
                        acc["identity"] = UNKNOWN_LABEL
                        acc["identity_reason"] = "simultaneous_serial_tie"
                        n_resolved_collisions += 1
                cand["identity"] = UNKNOWN_LABEL
                cand["identity_reason"] = "simultaneous_serial_tie"
                n_resolved_collisions += 1
            else:
                cand["identity"] = UNKNOWN_LABEL
                cand["identity_reason"] = "simultaneous_serial_dominated"
                n_resolved_collisions += 1

    return n_resolved_collisions


def identify_tracks(
    cls_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    friendly_by_group: dict[str, set[str]],
    cfg: IdentifyConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Asigna `identity` por `(split_group, track_id)` mediante votación de seriales."""
    base_cls = _ensure_split_group(cls_df, tracks_df)

    tr = tracks_df.copy()
    tr["split_group"] = tr["split_group"].astype(str)
    tr["track_id"] = tr["track_id"].astype(str)

    # Ventana temporal [t_start_ms, t_end_ms] de cada track para detectar solapes
    if "ts_ms" in tr.columns:
        time_bounds = (
            tr.groupby(["split_group", "track_id"], sort=False)["ts_ms"]
            .agg(t_start_ms="min", t_end_ms="max")
            .to_dict("index")
        )
    else:
        time_bounds = {}

    if cfg.serial_col not in tr.columns:
        raise ValueError(
            f"`tracks.parquet` no contiene la columna `{cfg.serial_col}`."
        )

    tr_hints, sensor_filter_col = _filter_rf_cyber_rows(tr)
    tr_hints = tr_hints[tr_hints[cfg.serial_col].notna()][
        ["split_group", "track_id", cfg.serial_col]
    ]

    # Pre-extraer tokens por grupo para poder canonicalizar prefijos dentro de cada split_group
    raw_tokens_by_track: dict[tuple[str, str], list[str]] = {}
    group_valid_serials: dict[str, set[str]] = {}

    for (group, track_id), grp in tr_hints.groupby(["split_group", "track_id"], sort=False):
        friendly_set = friendly_by_group.get(group, set())
        valid_tokens: list[str] = []
        for raw_val in grp[cfg.serial_col]:
            for tok in _extract_serial_tokens(raw_val):
                if _is_valid_track_serial(tok, friendly_set):
                    valid_tokens.append(tok)
        if valid_tokens:
            raw_tokens_by_track[(group, track_id)] = valid_tokens
            group_valid_serials.setdefault(group, set()).update(valid_tokens)

    records: list[dict[str, Any]] = []
    for _, row in base_cls.iterrows():
        group = row["split_group"]
        track_id = row["track_id"]
        cls_label = str(row.get("classification", UNKNOWN_LABEL))
        bounds = time_bounds.get((group, track_id), {"t_start_ms": 0, "t_end_ms": 0})
        t_start = int(bounds["t_start_ms"])
        t_end = int(bounds["t_end_ms"])

        rec: dict[str, Any] = {
            "split_group": group,
            "track_id": track_id,
            "classification": cls_label,
            "identity": UNKNOWN_LABEL,
            "serial_resolved": None,
            "serial_votes": 0,
            "serial_total_votes": 0,
            "serial_vote_share": 0.0,
            "identity_reason": "no_serial",
            "t_start_ms": t_start,
            "t_end_ms": t_end,
        }

        # 1) Si no es dron, siempre Unknown
        if cls_label.strip().lower() == NON_DRONE_CLASS.lower():
            rec["identity_reason"] = "non_drone"
            records.append(rec)
            continue

        # 2) Solo evaluar escenarios que dispongan de lista de amigos (eval)
        if group not in friendly_by_group:
            rec["identity_reason"] = "no_friendly_list_for_group"
            records.append(rec)
            continue

        friendly_set = friendly_by_group[group]
        raw_tokens = raw_tokens_by_track.get((group, track_id), [])
        if not raw_tokens:
            rec["identity_reason"] = "no_serial"
            records.append(rec)
            continue

        # 3) Canonicalización y votación por mayoría
        group_pool = group_valid_serials.get(group, set())
        canon_tokens = [
            _canonicalize_serial(tok, friendly_set, group_pool, cfg.min_suffix_len)
            for tok in raw_tokens
        ]
        counts = Counter(canon_tokens)
        total_votes = sum(counts.values())
        ranked = counts.most_common()
        best_serial, best_votes = ranked[0]
        share = best_votes / total_votes

        rec["serial_votes"] = int(best_votes)
        rec["serial_total_votes"] = int(total_votes)
        rec["serial_vote_share"] = float(share)

        if best_votes < cfg.min_votes:
            rec["identity_reason"] = f"insufficient_votes(<{cfg.min_votes})"
            records.append(rec)
            continue

        is_tie = len(ranked) > 1 and ranked[1][1] == best_votes
        if is_tie or share <= cfg.min_majority_ratio:
            rec["identity_reason"] = "vote_conflict_or_tie"
            records.append(rec)
            continue

        rec["serial_resolved"] = best_serial
        if best_serial in friendly_set:
            rec["identity"] = FRIENDLY_LABEL
            rec["identity_reason"] = "friendly_match"
        else:
            rec["identity"] = HOSTILE_LABEL
            rec["identity_reason"] = "unlisted_serial"

        records.append(rec)

    n_collisions = _resolve_simultaneous_collisions(records, cfg.overlap_margin_ms)

    out_df = pd.DataFrame(records).drop(columns=["t_start_ms", "t_end_ms"])
    stats = {
        "sensor_filter_col": sensor_filter_col,
        "n_tracks": len(out_df),
        "n_friendly": int((out_df["identity"] == FRIENDLY_LABEL).sum()),
        "n_hostile": int((out_df["identity"] == HOSTILE_LABEL).sum()),
        "n_unknown": int((out_df["identity"] == UNKNOWN_LABEL).sum()),
        "n_collisions_resolved": n_collisions,
    }
    return out_df, stats


def print_identify_report(
    out_df: pd.DataFrame,
    friendly_by_group: dict[str, set[str]],
    stats: dict[str, Any],
    cfg: IdentifyConfig,
) -> None:
    print("=" * 84)
    print("REPORTE DE IDENTIFICACIÓN DE DRONES (Friendly / Hostile / Unknown)")
    print("=" * 84)
    print(f"Clasificación   : {cfg.classification_path}")
    print(f"Tracks          : {cfg.tracks_path} (col='{cfg.serial_col}')")
    print(f"Lista amigos    : {cfg.friendly_path} ({len(friendly_by_group)} split_groups)")
    print(f"Sidecar salida  : {cfg.output_path}")
    print(
        f"Filtro RF/Cyber : {stats['sensor_filter_col'] or 'implícito en sensor_serial_hint'} | "
        f"min_votes={cfg.min_votes} | min_majority>{cfg.min_majority_ratio:.2f}"
    )
    print(
        f"Resumen global  : {stats['n_tracks']} tracks -> "
        f"Friendly={stats['n_friendly']}, Hostile={stats['n_hostile']}, "
        f"Unknown={stats['n_unknown']} (colisiones simultáneas resueltas: {stats['n_collisions_resolved']})"
    )

    print("\n=== DESGLOSE POR SPLIT_GROUP ===")
    header = (
        f"{'Split Group':<28} {'Tracks':>6} {'Friend':>7} {'Hostil':>7} "
        f"{'Unkn':>6} {'NonDrn':>7} {'ListaOK':>7}"
    )
    print(header)
    print("-" * len(header))
    for group, grp in out_df.groupby("split_group", sort=True):
        n_f = int((grp["identity"] == FRIENDLY_LABEL).sum())
        n_h = int((grp["identity"] == HOSTILE_LABEL).sum())
        n_u = int((grp["identity"] == UNKNOWN_LABEL).sum())
        n_nd = int((grp["identity_reason"] == "non_drone").sum())
        has_list = "sí" if group in friendly_by_group else "no"
        print(
            f"{str(group)[:28]:<28} {len(grp):>6d} {n_f:>7d} {n_h:>7d} "
            f"{n_u:>6d} {n_nd:>7d} {has_list:>7}"
        )

    print("\n=== MOTIVOS DE ASIGNACIÓN ===")
    for reason, count in out_df["identity_reason"].value_counts().items():
        print(f"  {reason:<32} {int(count):>5d}")

    identified = out_df[out_df["identity"].isin([FRIENDLY_LABEL, HOSTILE_LABEL])]
    if not identified.empty:
        print("\n=== TRACKS IDENTIFICADOS (Friendly / Hostile) ===")
        for _, r in identified.sort_values(["split_group", "identity", "track_id"]).iterrows():
            print(
                f"  [{r['split_group']}] track={r['track_id']:<12} "
                f"{r['identity']:<8} serial={r['serial_resolved']:<22} "
                f"votos={int(r['serial_votes'])}/{int(r['serial_total_votes'])} "
                f"({r['serial_vote_share']*100:.0f}%)"
            )
    print("=" * 84)


def run_identify(cfg: IdentifyConfig) -> pd.DataFrame:
    cls_df = pd.read_parquet(cfg.classification_path)
    tracks_df = pd.read_parquet(cfg.tracks_path)
    friendly_by_group = _load_friendly_by_group(cfg.friendly_path, eval_only=cfg.eval_only)

    out_df, stats = identify_tracks(cls_df, tracks_df, friendly_by_group, cfg)
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(cfg.output_path, index=False)
    print_identify_report(out_df, friendly_by_group, stats, cfg)
    return out_df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Identifica tracks (Friendly/Hostile/Unknown) y genera reports/identification.parquet."
    )
    parser.add_argument(
        "--classification",
        type=Path,
        default=Path("reports/classification.parquet"),
        help="Ruta a reports/classification.parquet.",
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        default=Path("reports/tracks.parquet"),
        help="Ruta a reports/tracks.parquet.",
    )
    parser.add_argument(
        "--friendly",
        type=Path,
        default=Path("data/interim/friendly_uas.parquet"),
        help="Ruta a interim/friendly_uas.parquet.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/identification.parquet"),
        help="Ruta de salida del sidecar identification.parquet.",
    )
    parser.add_argument(
        "--serial-col",
        type=str,
        default="sensor_serial_hint",
        help="Columna de tracks.parquet con el serial reportado por RF/Cyber.",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=2,
        help="Mínimo de detecciones con el serial ganador para no dejarlo en Unknown.",
    )
    parser.add_argument(
        "--min-majority",
        type=float,
        default=0.5,
        help="Proporción mínima estricta del serial ganador sobre el total de votos (default: 0.5).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = IdentifyConfig(
        classification_path=args.classification,
        tracks_path=args.tracks,
        friendly_path=args.friendly,
        output_path=args.output,
        serial_col=args.serial_col,
        min_votes=args.min_votes,
        min_majority_ratio=args.min_majority,
    )
    run_identify(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())