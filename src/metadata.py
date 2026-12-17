"""Extracción de metadatos de sensores.

Existe porque modelo, protocolo, serial y frecuencia están repartidos entre
`objectInfo`, `trackInfo`, `additionalInformation`, `signal` e `id`, y las
unidades no son homogéneas; por eso los busca y normaliza.
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from src.identify import looks_like_serial, normalize_serial
from src.parsing import clean_text, safe_float


def _norm_key(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


@lru_cache(maxsize=16384)
def parse_literal(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (list, dict)):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    for _ in range(3):
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            try:
                value = json.loads(text)
            except (ValueError, TypeError):
                return None
        if isinstance(value, str) and value != text and value.strip().startswith(("[", "{", "(")):
            text = value.strip()
            continue
        return value
    return None


def meta_items(raw: Any) -> list[dict[str, Any]]:
    value = parse_literal(raw)
    if isinstance(value, str):
        value = parse_literal(value)
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def lookup_value(items: list[dict[str, Any]], *keys: str) -> Any:
    wanted = {_norm_key(key) for key in keys}
    for item in items:
        if _norm_key(item.get("type")) in wanted:
            return item.get("value")
    for item in items:
        for key, value in item.items():
            if _norm_key(key) in wanted:
                return value
    return None


_lookup = lookup_value


def parse_drone_event(items: list[dict[str, Any]]) -> dict[str, Any]:
    for item in items:
        if _norm_key(item.get("type")) != "drone event info":
            continue
        raw_value = item.get("value")
        if not isinstance(raw_value, str):
            continue
        event: dict[str, Any] = {}
        try:
            parsed = json.loads(raw_value)
            if isinstance(parsed, dict):
                event = parsed
        except (ValueError, TypeError):
            event = {}
        if not event:
            for key in ("id", "serial_number", "factory_name", "can_takeover", "speed_ms"):
                match = re.search(rf"{key}\s*:\s*([^,}}]+)", raw_value)
                if match:
                    event[key] = match.group(1).strip().strip('"').strip("'")
        return event
    return {}


def infer_serial(value: Any) -> str | None:
    if looks_like_serial(value):
        return normalize_serial(value)
    return None


def looks_like_protocol(value: Any) -> bool:
    text = clean_text(value)
    if not text:
        return False
    upper = text.upper()
    if len(upper) > 40:
        return False
    return any(
        token in upper
        for token in ("OCUSYNC", "LIGHTBRIDGE", "WIFIBROADCAST", "WIFI", "ANALOG", "ELRS", "CROSSFIRE")
    )


def infer_manufacturer(model: Any) -> str | None:
    text = clean_text(model)
    if not text:
        return None
    lower = text.lower()
    if any(token in lower for token in ("dji", "mavic", "matrice", "phantom", "inspire", "mini", "air 2", "air2")):
        return "DJI"
    if any(token in lower for token in ("autel", "evo")):
        return "Autel"
    if any(token in lower for token in ("parrot", "anafi")):
        return "Parrot"
    if "skydio" in lower:
        return "Skydio"
    if any(token in lower for token in ("quantum", "vector")):
        return "Quantum Vector"
    if "heidrun" in lower:
        return "Heidrun"
    if "skyranger" in lower:
        return "Skyranger"
    return None


MODEL_ALIASES = {
    "mavic 3": "DJI Mavic 3",
    "dji mavic 3": "DJI Mavic 3",
    "matrice 300": "DJI Matrice 300",
    "dji matrice 300": "DJI Matrice 300",
    "autel evo2": "Autel Evo 2",
    "autel evo 2": "Autel Evo 2",
    "anafi": "Parrot Anafi",
    "parrot anafi": "Parrot Anafi",
    "vector": "Quantum Vector",
    "quantum vector": "Quantum Vector",
    "fpv": "FPV",
    "rq": "RQ",
    "skydio x10d": "Skydio X10D",
    "heidrun": "Heidrun",
    "skyranger": "Skyranger",
}


def normalize_model(model: Any) -> str | None:
    text = clean_text(model)
    if not text:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    key = text.lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    return text


def freq_to_mhz(value: Any) -> float:
    number = safe_float(value)
    if not math.isfinite(number) or number <= 0:
        return math.nan
    if number >= 1e8:
        return number / 1e6
    if number >= 1e5:
        return number / 1e3
    return number


def parse_freq(raw: Any) -> tuple[float, float]:
    items = meta_items(raw)
    values: list[float] = []
    for item in items:
        for key in ("centreFrequency", "centerFrequency", "frequency", "freq"):
            if key in item:
                value = freq_to_mhz(item.get(key))
                if math.isfinite(value):
                    values.append(value)
    if not values:
        return math.nan, math.nan
    return min(values), max(values)


def freq_band(freq_mhz: float, bands: list[dict[str, Any]]) -> str | None:
    if not math.isfinite(freq_mhz):
        return None
    for band in bands:
        if float(band["min"]) <= freq_mhz <= float(band["max"]):
            return str(band["name"])
    return f"{freq_mhz:.0f} MHz"


def extract_metadata(row: dict[str, Any], bands: list[dict[str, Any]]) -> dict[str, Any]:
    """Extrae serial, modelo, fabricante, protocolo, frecuencia y metadatos de una fila."""
    object_items = meta_items(row.get("objectInfo"))
    track_items = meta_items(row.get("trackInfo"))
    additional_items = meta_items(row.get("additionalInformation"))
    event = parse_drone_event(object_items)
    serial_raw = _lookup(object_items, "serial number", "serial_number", "serial", "drone serial")
    if not serial_raw:
        serial_raw = event.get("serial_number") or event.get("serial")
    if not serial_raw:
        serial_raw = infer_serial(row.get("id"))
    serial = normalize_serial(serial_raw)
    model_raw = (
        _lookup(object_items, "model", "uav model", "drone model")
        or event.get("factory_name")
        or _lookup(track_items, "model")
    )
    manufacturer = (
        _lookup(object_items, "droneMaker", "drone maker", "manufacturer", "factory name")
        or event.get("factory_name")
        or infer_manufacturer(model_raw)
    )
    protocol = (
        _lookup(object_items, "protocol", "technology", "transmission technology")
        or _lookup(track_items, "protocol")
        or _lookup(additional_items, "protocol")
    )
    if not protocol and looks_like_protocol(row.get("id")):
        protocol = clean_text(row.get("id"))
    freq_min, freq_max = parse_freq(row.get("signal"))
    freq_mhz = freq_max if math.isfinite(freq_max) else freq_min
    return {
        "serial": serial,
        "serial_raw": clean_text(serial_raw),
        "model": clean_text(model_raw),
        "model_norm": normalize_model(model_raw),
        "manufacturer": clean_text(manufacturer),
        "protocol": clean_text(protocol),
        "freq_mhz": freq_mhz,
        "freq_mhz_min": freq_min,
        "freq_mhz_max": freq_max,
        "freq_band": freq_band(freq_mhz, bands),
        "drone_mac": clean_text(_lookup(object_items, "droneMac", "drone mac")),
        "ap_mac": clean_text(_lookup(object_items, "apMac", "ap mac")),
        "pilot_mac": clean_text(_lookup(object_items, "pilotMac", "pilot mac")),
        "remote_id": clean_text(_lookup(object_items, "Remote ID operator ID", "operator id")),
        "heading_deg": safe_float(_lookup(object_items, "heading")),
        "channel": clean_text(_lookup(object_items, "channel")),
        "event_id": clean_text(event.get("id")),
        "event_serial": normalize_serial(event.get("serial_number")),
        "event_factory": clean_text(event.get("factory_name")),
        "event_takeover": clean_text(event.get("can_takeover")),
        "track_id_raw": clean_text(_lookup(track_items, "trackId", "track id")),
    }


# ---------------------------------------------------------------------------
# Sidecar `reports/metadata.parquet`: ficha técnica por track
# ---------------------------------------------------------------------------

DRONE_CLASSES = frozenset({"Fixed Wing UAS", "Rotary Wing UAS"})
METADATA_COLUMNS = [
    "split_group",
    "track_id",
    "uav_model/manufacturer",
    "protocol",
    "serial_number",
    "signal_frequency_band",
]
METADATA_TIME_WINDOW_MS = 2_000
METADATA_MAX_DISTANCE_M = 100.0

MODEL_VALUES = (
    "DJI Mavic 3",
    "DJI Mavic 3 Enterprise",
    "MTRC 300R",
    "Autel Drone",
    "Parrot Anafi",
    "FPV",
    "FPV Chimera",
)
PROTOCOL_VALUES = (
    "DJI Ocusyinc",
    "Autel Skylink",
    "Wifi",
    "Video",
    "Digital video link type 2",
    "DIY Crossfire",
)
SERIAL_VALUES = (
    "F45TB21BR1AE03FP",
    "163DG1700154R3",
    "F5FHD233M00DEYG6",
    "1ZNBJAB00C00MQ",
    "1748FEV2HL7824051124",
)
BAND_VALUES = (
    "2400 – 2483.5",
    "5725 – 5850",
    "902 – 928",
    "5150 – 5250",
    "2200 – 2500",
)

_MODEL_ALIASES = {
    "mtrc 300r": "MTRC 300R",
    "autel drone": "Autel Drone",
    "autel evo 2": "Autel Drone",
    "anafi": "Parrot Anafi",
    "anafi se": "Parrot Anafi",
    "parrot anafi": "Parrot Anafi",
    "mavic 3": "DJI Mavic 3",
    "dji mavic 3": "DJI Mavic 3",
    "mavic 3 e": "DJI Mavic 3 Enterprise",
    "mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "dji mavic 3 enterprise": "DJI Mavic 3 Enterprise",
    "diy dji o3": "FPV",
    "diy crossfire": "FPV",
    "fpv": "FPV",
    "fpv chimera": "FPV Chimera",
}
_MANUFACTURER_ALIASES = {
    "autel": "Autel Drone",
    "parrot": "Parrot Anafi",
}
_PROTOCOL_ALIASES = {
    "ocusync": "DJI Ocusyinc",
    "dji ocusync": "DJI Ocusyinc",
    "dji ocusyncccf": "DJI Ocusyinc",
    "sv-ocusync": "DJI Ocusyinc",
    "wifi": "Wifi",
    "autel skylink": "Autel Skylink",
    "digital video link type 2": "Digital video link type 2",
    "video": "Video",
    "diy crossfire": "DIY Crossfire",
}
_BAND_RANGES = (
    (902.0, 928.0, "902 – 928"),
    (2400.0, 2483.5, "2400 – 2483.5"),
    (5150.0, 5250.0, "5150 – 5250"),
    (5725.0, 5850.0, "5725 – 5850"),
    (2200.0, 2500.0, "2200 – 2500"),
)


def canonical_model(model: Any, manufacturer: Any = None) -> str | None:
    """Traduce modelo o fabricante al vocabulario de la plantilla."""
    text = clean_text(model)
    if text:
        key = re.sub(r"\s+", " ", text).strip().lower()
        if key in _MODEL_ALIASES:
            return _MODEL_ALIASES[key]
        for value in MODEL_VALUES:
            if key == value.lower():
                return value
    maker = clean_text(manufacturer)
    if maker:
        return _MANUFACTURER_ALIASES.get(maker.strip().lower())
    return None


def canonical_protocol(protocol: Any) -> str | None:
    """Traduce el protocolo al vocabulario de la plantilla."""
    text = clean_text(protocol)
    if not text:
        return None
    return _PROTOCOL_ALIASES.get(re.sub(r"\s+", " ", text).strip().lower())


def canonical_serial(serial: Any) -> str | None:
    """Ajusta el serial a uno de los valores admitidos por la plantilla."""
    value = normalize_serial(serial)
    if value is None:
        return None
    for allowed in SERIAL_VALUES:
        if allowed in value:
            return allowed
    return None


def canonical_band(freq_mhz: Any, freq_band: Any = None) -> str | None:
    """Traduce frecuencia o banda al rango admitido por la plantilla."""
    number = safe_float(freq_mhz)
    if math.isfinite(number):
        for low, high, name in _BAND_RANGES:
            if low <= number <= high:
                return name
    text = clean_text(freq_band)
    if text:
        if "2.4" in text:
            return "2400 – 2483.5"
        if "5.8" in text:
            return "5725 – 5850"
    return None


def _vote(values: list[str | None]) -> str | None:
    """Devuelve el valor más votado; empate o sin votos -> None."""
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    ranked = Counter(clean).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _prepare_readings(detections: pd.DataFrame) -> pd.DataFrame:
    """Filas cyber/RF con posición cruda disponible."""
    frame = detections[detections["sensor_type"].isin(["cyber", "rf"])].copy()
    frame["pos_n"] = frame["raw_n"].where(np.isfinite(frame["raw_n"]), frame["n"])
    frame["pos_e"] = frame["raw_e"].where(np.isfinite(frame["raw_e"]), frame["e"])
    return frame


def _readings_for_track(
    track: pd.DataFrame,
    readings: pd.DataFrame,
    time_window_ms: int,
    max_distance_m: float,
) -> list[Any]:
    """Lecturas del grupo cercanas en tiempo y, si tienen posición, en espacio."""
    ordered = track.sort_values("ts_ms")
    times = ordered["ts_ms"].to_numpy(dtype=np.int64)
    north = ordered["n"].to_numpy(dtype=float)
    east = ordered["e"].to_numpy(dtype=float)
    if len(times) == 0:
        return []
    candidates = readings[
        (readings["ts_ms"] >= int(times[0]) - time_window_ms)
        & (readings["ts_ms"] <= int(times[-1]) + time_window_ms)
    ]
    accepted: list[Any] = []
    for reading in candidates.itertuples(index=False):
        index = int(np.searchsorted(times, int(reading.ts_ms)))
        neighbours = [i for i in (index - 1, index) if 0 <= i < len(times)]
        if not neighbours:
            continue
        if math.isfinite(reading.pos_n) and math.isfinite(reading.pos_e):
            distance = min(
                math.hypot(reading.pos_n - north[i], reading.pos_e - east[i])
                for i in neighbours
            )
            if distance > max_distance_m:
                continue
        accepted.append(reading)
    return accepted


def build_metadata_tracks(
    tracks: pd.DataFrame,
    detections: pd.DataFrame,
    time_window_ms: int = METADATA_TIME_WINDOW_MS,
    max_distance_m: float = METADATA_MAX_DISTANCE_M,
) -> pd.DataFrame:
    """Ficha técnica por track: asocia lecturas cyber/RF y vota cada campo."""
    readings = _prepare_readings(detections)
    by_group = {
        str(group): frame
        for group, frame in readings.groupby("split_group", sort=False)
    }
    rows: list[dict[str, Any]] = []
    for (group, track_id), track in tracks.groupby(
        ["split_group", "track_id"], sort=False
    ):
        group = str(group)
        accepted = _readings_for_track(
            track,
            by_group.get(group, readings.iloc[0:0]),
            time_window_ms,
            max_distance_m,
        )
        model = _vote(
            [canonical_model(row.model, row.manufacturer) for row in accepted]
        )
        protocol = _vote([canonical_protocol(row.protocol) for row in accepted])
        serial = _vote(
            [
                canonical_serial(row.serial_norm)
                for row in accepted
                if str(row.class_norm) in DRONE_CLASSES
            ]
        )
        band = _vote(
            [canonical_band(row.freq_mhz, row.freq_band) for row in accepted]
        )
        rows.append(
            {
                "split_group": group,
                "track_id": str(track_id),
                "uav_model/manufacturer": model or "Unknown",
                "protocol": protocol or "Unknown",
                "serial_number": serial or "Unknown",
                "signal_frequency_band": band or "Unknown",
            }
        )
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def run_metadata(cfg: Any) -> dict[str, Any]:
    """Escribe `reports/metadata.parquet` desde tracks y detecciones."""
    tracks = pd.read_parquet(cfg.reports / "tracks.parquet")
    detections = pd.read_parquet(cfg.interim / "detections.parquet")
    sidecar = build_metadata_tracks(tracks, detections)
    output = cfg.reports / "metadata.parquet"
    sidecar.to_parquet(output, index=False)
    counts = {
        column: int((sidecar[column] != "Unknown").sum())
        for column in METADATA_COLUMNS[2:]
    }
    return {
        "output": str(output),
        "tracks": int(len(sidecar)),
        "with_value": counts,
        "by_split_group": {
            str(group): int(len(frame))
            for group, frame in sidecar.groupby("split_group", sort=True)
        },
    }
