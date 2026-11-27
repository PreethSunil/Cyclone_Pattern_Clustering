"""Parse HURDAT2 track records and derive clustering features."""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source" / "hurdat2_atlantic_1851_2025.txt"
DEST = ROOT / "data" / "cyclone_observations.csv"
START_YEAR = 1851
END_YEAR = 2014


def coordinate(value: str) -> float:
    value = value.strip()
    if not value or value[-1] not in "NSEW":
        raise ValueError(value)
    amount = float(value[:-1])
    return -amount if value[-1] in "SW" else amount


def number(value: str) -> float | None:
    try:
        result = float(value.strip())
        return None if result < 0 or result == 9999 else result
    except (ValueError, AttributeError):
        return None


def category(status: str, wind: float | None) -> str:
    if status == "TD":
        return "Tropical Depression"
    if status == "TS":
        return "Tropical Storm"
    if status not in {"HU", "TY"} or wind is None:
        return "Other / subtropical"
    if wind < 64:
        return "Tropical Storm"
    thresholds = [(83, "Category 1"), (96, "Category 2"), (113, "Category 3"),
                  (137, "Category 4"), (float("inf"), "Category 5")]
    for upper, label in thresholds:
        if wind < upper:
            return label
    return "Category 5"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def parse_records(path: Path = SOURCE) -> list[dict]:
    storms: list[dict] = []
    current = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = [item.strip() for item in line.split(",")]
        if not fields or not fields[0]:
            continue
        if fields[0][:2] in {"AL", "EP", "CP"} and len(fields) <= 4:
            current = {"id": fields[0], "name": fields[1].strip(), "points": []}
            storms.append(current)
            continue
        if current is None or len(fields) < 8 or not fields[0][:4].isdigit():
            continue
        year = int(fields[0][:4])
        if not START_YEAR <= year <= END_YEAR:
            continue
        try:
            timestamp = datetime.strptime(fields[0] + fields[1].zfill(4), "%Y%m%d%H%M")
            lat, lon = coordinate(fields[4]), coordinate(fields[5])
        except (ValueError, IndexError):
            continue
        status = fields[3].upper()
        wind = number(fields[6])
        pressure = number(fields[7]) if len(fields) > 7 else None
        radii = [number(v) for v in fields[8:12]]
        valid_radii = [v for v in radii if v is not None and v > 0]
        current["points"].append({
            "event_id": current["id"], "storm_name": current["name"].title(),
            "date_time_utc": timestamp.isoformat(sep=" "), "year": year,
            "status": status, "latitude": lat, "longitude": lon,
            "max_wind_kt": wind, "min_pressure_mb": pressure,
            "r34_mean_nm": sum(valid_radii) / len(valid_radii) if valid_radii else None,
            "record_identifier": fields[2] or "-",
            "best_track_group": category(status, wind),
        })

    output = []
    for storm in storms:
        points = storm["points"]
        for index, row in enumerate(points):
            previous = points[index - 1] if index else None
            hours = 6.0
            if previous:
                try:
                    hours = max(1.0, (datetime.fromisoformat(row["date_time_utc"]) -
                                      datetime.fromisoformat(previous["date_time_utc"])).total_seconds() / 3600)
                except ValueError:
                    pass
            distance = haversine_km(previous["latitude"], previous["longitude"], row["latitude"], row["longitude"]) if previous else None
            row["storm_speed_kmh"] = distance / hours if distance is not None else None
            row["wind_change_6h_kt"] = ((row["max_wind_kt"] - previous["max_wind_kt"]) * 6 / hours
                                         if previous and row["max_wind_kt"] is not None and previous["max_wind_kt"] is not None else None)
            row["pressure_change_6h_mb"] = ((row["min_pressure_mb"] - previous["min_pressure_mb"]) * 6 / hours
                                             if previous and row["min_pressure_mb"] is not None and previous["min_pressure_mb"] is not None else None)
            output.append(row)
    return output


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Raw HURDAT2 file not found: {SOURCE}")
    rows = parse_records()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):,} observations from {START_YEAR}-{END_YEAR} to {DEST}")


if __name__ == "__main__":
    main()
