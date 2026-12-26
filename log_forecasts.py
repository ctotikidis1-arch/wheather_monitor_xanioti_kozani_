import math
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
OUT_CSV = str(BASE_DIR / "forecast_snapshots.csv")
MAX_LEAD_HOURS = 120  # Κρατάμε έως 5 ημέρες μπροστά ανά snapshot
LOCAL_TZ = ZoneInfo("Europe/Athens")

MET_NO_HEADERS = {
    "User-Agent": "KozaniWeatherMonitor/1.0 (c.totikidis1@gmail.com)",
}

STATIONS = {
    "kozani": (40.289, 21.797),
    "chanioti": (40.000, 23.576),
    "tsotyli": (40.264, 21.326),
}


def compute_dew_point_c(temp_c, rh_pct):
    if temp_c is None or rh_pct is None:
        return None
    rh = max(1.0, min(100.0, float(rh_pct)))
    t = float(temp_c)
    a, b = 17.625, 243.04
    gamma = (a * t / (b + t)) + math.log(rh / 100.0)
    return round((b * gamma) / (a - gamma), 2)


def fetch_snapshot(station: str, lat: float, lon: float, run_utc: datetime) -> pd.DataFrame:
    url = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
    resp = requests.get(
        url,
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=MET_NO_HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    timeseries = resp.json().get("properties", {}).get("timeseries", [])

    run_local = run_utc.astimezone(LOCAL_TZ)
    run_str = run_local.strftime("%Y-%m-%d %H:%M:%S")
    rows = []

    for item in timeseries:
        ts_utc = pd.to_datetime(item.get("time"), utc=True, errors="coerce")
        if pd.isna(ts_utc):
            continue
        target_utc = ts_utc.to_pydatetime()
        lead_hours = (target_utc - run_utc).total_seconds() / 3600.0
        if lead_hours < -1 or lead_hours > MAX_LEAD_HOURS:
            continue

        target_local = target_utc.astimezone(LOCAL_TZ)
        details = item.get("data", {}).get("instant", {}).get("details", {})

        temp = details.get("air_temperature")
        hum = details.get("relative_humidity")
        dew = details.get("dew_point_temperature")
        if dew is None and temp is not None and hum is not None:
            dew = compute_dew_point_c(temp, hum)

        rows.append(
            {
                "station": station,
                "run_time": run_str,
                "target_time": target_local.strftime("%Y-%m-%d %H:%M:%S"),
                "lead_hours": round(lead_hours, 2),
                "temp_fc": temp,
                "hum_fc": hum,
                "dew_fc": dew,
                "wind_fc": details.get("wind_speed"),
                "dir_fc": details.get("wind_from_direction"),
            }
        )

    return pd.DataFrame(rows)


def main():
    run_utc = datetime.now(timezone.utc)
    frames = []
    for station, (lat, lon) in STATIONS.items():
        df_st = fetch_snapshot(station, lat, lon, run_utc)
        frames.append(df_st)

    new_df = pd.concat(frames, ignore_index=True)
    if new_df.empty:
        print("Δεν ελήφθησαν δεδομένα.")
        return

    if os.path.exists(OUT_CSV):
        old_df = pd.read_csv(OUT_CSV, sep=";", encoding="utf-8-sig")
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["station", "run_time", "target_time"], keep="last"
        )
    else:
        combined = new_df

    Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_CSV, sep=";", index=False, encoding="utf-8-sig")
    print(f"OK: Αποθηκεύτηκαν {len(new_df)} γραμμές (σύνολο: {len(combined)}) -> {OUT_CSV}")


if __name__ == "__main__":
    main()