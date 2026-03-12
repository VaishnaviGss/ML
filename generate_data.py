"""
generate_data.py
Generates realistic synthetic historical ship arrival data and saves to data/ship_arrivals.csv
"""

import os
import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)

# ── Directory setup ──────────────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────────
N = 5500  # number of records

VESSEL_TYPES = ["container", "tanker", "bulk_carrier", "cargo", "passenger"]

# Typical cruising speed ranges (min, max) knots per vessel type
VESSEL_SPEED_RANGES = {
    "container":   (18, 25),
    "tanker":      (12, 16),
    "bulk_carrier":(10, 15),
    "cargo":       (12, 18),
    "passenger":   (18, 25),
}

ORIGIN_PORTS = [
    "Hong_Kong", "Busan", "Tokyo", "Mumbai", "Santos",
    "New_York", "Hamburg", "Antwerp", "Piraeus", "Jeddah",
]

DESTINATION_PORTS = [
    "Rotterdam", "Singapore", "Shanghai", "Los_Angeles", "Dubai",
]

# Approximate distance ranges (nm) between origin/destination pairs
# We use a simple lookup with some jitter; otherwise distance is drawn uniformly
DISTANCE_HINTS = {
    # (origin, destination): (min_nm, max_nm)
    ("Hong_Kong",  "Shanghai"):      (700,   900),
    ("Hong_Kong",  "Singapore"):     (1400,  1700),
    ("Busan",      "Shanghai"):      (500,   700),
    ("Busan",      "Rotterdam"):     (11000, 12000),
    ("Tokyo",      "Los_Angeles"):   (4700,  5200),
    ("Mumbai",     "Dubai"):         (1000,  1400),
    ("Mumbai",     "Rotterdam"):     (7000,  8000),
    ("Santos",     "Rotterdam"):     (5200,  6000),
    ("New_York",   "Rotterdam"):     (3200,  3800),
    ("Hamburg",    "Rotterdam"):     (500,   700),
    ("Antwerp",    "Rotterdam"):     (100,   300),
    ("Piraeus",    "Dubai"):         (3000,  4000),
    ("Jeddah",     "Dubai"):         (900,   1300),
    ("Jeddah",     "Singapore"):     (4000,  5000),
}


def sample_distance(origin: str, destination: str) -> float:
    key = (origin, destination)
    if key in DISTANCE_HINTS:
        lo, hi = DISTANCE_HINTS[key]
    else:
        lo, hi = 500, 12000
    return np.random.uniform(lo, hi)


def generate_records(n: int) -> pd.DataFrame:
    records = []

    for i in range(n):
        vessel_id   = f"V{str(i + 1).zfill(5)}"
        vessel_type = np.random.choice(VESSEL_TYPES)

        origin_port      = np.random.choice(ORIGIN_PORTS)
        destination_port = np.random.choice(DESTINATION_PORTS)

        # Distance
        distance_nm = sample_distance(origin_port, destination_port)

        # Speed (drawn from vessel-type range, slightly affected by cargo weight later)
        spd_lo, spd_hi      = VESSEL_SPEED_RANGES[vessel_type]
        vessel_speed_knots  = np.random.uniform(spd_lo, spd_hi)

        # Weather
        wind_speed_knots = float(np.random.exponential(scale=10))
        wind_speed_knots = np.clip(wind_speed_knots, 0, 50)
        wave_height_m    = np.random.exponential(scale=1.2)
        wave_height_m    = np.clip(wave_height_m, 0, 8)
        visibility_km    = np.random.uniform(1, 30)

        # Port congestion
        port_congestion_index = np.random.uniform(0, 10)
        vessels_waiting       = int(np.random.poisson(lam=port_congestion_index * 2))
        vessels_waiting       = np.clip(vessels_waiting, 0, 30)

        # Cargo
        cargo_weight_tons = np.random.uniform(500, 80000)

        # Slow down heavy vessels slightly
        if vessel_type in ("tanker", "bulk_carrier", "cargo"):
            weight_fraction = cargo_weight_tons / 80000          # 0..1
            vessel_speed_knots *= (1 - 0.08 * weight_fraction)   # up to 8% slower

        vessel_speed_knots = max(vessel_speed_knots, 6.0)

        # Departure time features
        departure_hour         = int(np.random.randint(0, 24))
        departure_day_of_week  = int(np.random.randint(0, 7))
        departure_month        = int(np.random.randint(1, 13))
        is_weekend             = int(departure_day_of_week >= 5)

        # Operational flags
        channel_draft_ok = int(np.random.random() > 0.15)   # 85% compatible
        pilot_required   = int(np.random.random() > 0.40)   # 60% require pilot

        # ── TARGET: actual_arrival_hours ────────────────────────────────────
        base_time = distance_nm / vessel_speed_knots

        # Weather delay only when conditions are rough
        severe_weather = int(wind_speed_knots > 20 or wave_height_m > 3)
        weather_delay  = severe_weather * (wind_speed_knots * 0.05 + wave_height_m * 0.3)

        # Congestion delay
        congestion_delay = port_congestion_index * 1.5 + vessels_waiting * 0.3

        # Draft / channel penalty
        draft_delay = 0 if channel_draft_ok else np.random.uniform(2, 8)

        # Pilot delay
        pilot_delay = pilot_required * np.random.uniform(1, 4)

        # Low-visibility delay (fog, etc.)
        visibility_delay = max(0, (5 - visibility_km) * 0.4) if visibility_km < 5 else 0

        # Gaussian noise
        noise = np.random.normal(0, 1.5)

        actual_arrival_hours = (
            base_time
            + weather_delay
            + congestion_delay
            + draft_delay
            + pilot_delay
            + visibility_delay
            + noise
        )
        # Clamp: at least 1 hour, at most a very long voyage
        actual_arrival_hours = max(1.0, actual_arrival_hours)

        records.append({
            "vessel_id":             vessel_id,
            "vessel_type":           vessel_type,
            "origin_port":           origin_port,
            "destination_port":      destination_port,
            "distance_nm":           round(distance_nm, 2),
            "vessel_speed_knots":    round(vessel_speed_knots, 2),
            "wind_speed_knots":      round(wind_speed_knots, 2),
            "wave_height_m":         round(wave_height_m, 2),
            "visibility_km":         round(visibility_km, 2),
            "port_congestion_index": round(port_congestion_index, 2),
            "vessels_waiting":       int(vessels_waiting),
            "cargo_weight_tons":     round(cargo_weight_tons, 1),
            "departure_hour":        departure_hour,
            "departure_day_of_week": departure_day_of_week,
            "departure_month":       departure_month,
            "is_weekend":            is_weekend,
            "channel_draft_ok":      channel_draft_ok,
            "pilot_required":        pilot_required,
            "actual_arrival_hours":  round(actual_arrival_hours, 4),
        })

    return pd.DataFrame(records)


def main():
    print(f"Generating {N} ship arrival records...")
    df = generate_records(N)

    # Basic sanity checks
    print(f"  Shape          : {df.shape}")
    print(f"  Arrival hours  : min={df['actual_arrival_hours'].min():.1f}  "
          f"max={df['actual_arrival_hours'].max():.1f}  "
          f"mean={df['actual_arrival_hours'].mean():.1f}")
    print(f"  Vessel types   : {df['vessel_type'].value_counts().to_dict()}")
    print(f"  Dest ports     : {df['destination_port'].value_counts().to_dict()}")

    csv_path   = os.path.join("data", "ship_arrivals.csv")
    excel_path = os.path.join("data", "ship_arrivals.xlsx")

    df.to_csv(csv_path, index=False)
    df.to_excel(excel_path, index=False)

    print(f"\nCSV  saved to: {os.path.abspath(csv_path)}")
    print(f"Excel saved to: {os.path.abspath(excel_path)}")


if __name__ == "__main__":
    main()
