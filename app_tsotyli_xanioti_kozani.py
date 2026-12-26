import math
import os
import time
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from  pathlib import Path

st.set_page_config(page_title="Live Weather Monitor", layout="wide")

POLL_SECONDS = 30  # Πόσο συχνά (σε δευτερόλεπτα) ελέγχει αν άλλαξε το CSV / ανανεώνει
BASE_DIR = Path(__file__).resolve().parent
FORECAST_SNAPSHOTS_CSV = str(BASE_DIR / "forecast_snapshots.csv")
FORECAST_SNAPSHOTS_CSV = str(BASE_DIR / "forecast_snapshots.csv")
MET_NO_HEADERS = {
    "User-Agent": "KozaniWeatherMonitor/1.0 (c.totikidis1@gmail.com)",
}

STATIONS = {
    "kozani": {
        "label": "Νέα Χαραυγή Κοζάνης",
        "mode": "csv",
        "filename": "Weather_Final_kozani.csv",
        "path": str(BASE_DIR / "Weather_Final_kozani.csv"),
        "desc": "Νέα Χαραυγή Κοζάνης (τοπικό CSV)",
    },
    "chanioti": {

        "label": "Χανιώτη Χαλκιδικής",
        "mode": "api",
        "lat": 40.000,
        "lon": 23.576,
        "desc": "Χανιώτη Χαλκιδικής (Live MET Norway API - Πρόγνωση)",
    },
    "tsotyli": {
        "label": "Τσοτύλι",
        "mode": "api",
        "lat": 40.264,
        "lon": 21.326,
        "desc": "Τσοτύλι Βοΐου (Live MET Norway API - Πρόγνωση)",
    },
}

EXPECTED_COLS = [
    "Time",
    "Temperature",
    "Humidity",
    "DewPoint",
    "WindSpeed",
    "WindDirection",
]

WIND_SECTORS_16 = [
    ("Β", "Βορράς / Τραμουντάνα"),
    ("ΒΒΑ", "Γρεγοτραμουντάνα"),
    ("ΒΑ", "Μέσης / Γρέγος"),
    ("ΑΒΑ", "Γρεγολεβάντης"),
    ("Α", "Απηλιώτης / Λεβάντης"),
    ("ΑΝΑ", "Σοροκολεβάντης"),
    ("ΝΑ", "Σορόκος / Εύρος"),
    ("ΝΝΑ", "Όστρια-σορόκος"),
    ("Ν", "Όστρια / Νότος"),
    ("ΝΝΔ", "Όστρια-γαρμπής"),
    ("ΝΔ", "Γαρμπής / Λίψ"),
    ("ΔΝΔ", "Πουνεντογαρμπής"),
    ("Δ", "Ζέφυρος / Πουνέντης"),
    ("ΔΒΔ", "Πουνεντομαΐστρος"),
    ("ΒΔ", "Σκύρων / Μαΐστρος"),
    ("ΒΒΔ", "Μαϊστροτραμουντάνα"),
]


def _safe_ascii_headers(headers: dict) -> dict:
    safe = {}
    for k, v in headers.items():
        safe[str(k)] = str(v).encode("ascii", errors="ignore").decode("ascii")
    if not safe.get("User-Agent"):
        safe["User-Agent"] = "KozaniWeatherMonitor/1.0 (c.totikidis1@gmail.com)"
    return safe


def _to_ns_naive(series: pd.Series) -> pd.Series:
    """Μετατρέπει με ασφάλεια σε datetime64[ns] χωρίς timezone (συμβατό με merge_asof)."""
    dt = pd.to_datetime(series, errors="coerce")
    try:
        if getattr(dt.dt, "tz", None) is not None:
            dt = dt.dt.tz_localize(None)
    except AttributeError:
        pass
    return dt.astype("datetime64[ns]")


def parse_dates_safe(series):
    """Διαβάζει ευρωπαϊκές ημερομηνίες/ώρες χωρίς να χάνει ημέρες > 12 ή μονοψήφια Η/Μ."""
    s = (
        series.astype(str)
        .str.strip()
        .str.replace("-", "/", regex=False)
        .str.replace(".", "/", regex=False)
    )
    parsed = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    formats = [
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
    ]
    for fmt in formats:
        mask = parsed.isna()
        if not mask.any():
            break
        parsed.loc[mask] = _to_ns_naive(
            pd.to_datetime(s.loc[mask], format=fmt, errors="coerce")
        )

    mask = parsed.isna()
    if mask.any():
        parsed.loc[mask] = _to_ns_naive(
            pd.to_datetime(s.loc[mask], dayfirst=True, errors="coerce")
        )
    return parsed.astype("datetime64[ns]")


def filter_by_window(df_in, dt_col, window_type):
    """Φιλτράρει το DataFrame με βάση το επιλεγμένο χρονικό παράθυρο."""
    d = df_in.dropna(subset=[dt_col]).copy()
    if d.empty:
        now = datetime.now()
        return d, now - timedelta(days=5), now

    max_date = d[dt_col].max()
    if window_type == "Τελευταίες 5 ημέρες":
        start_date = max_date - timedelta(days=5)
    elif window_type == "Τελευταίος 1 μήνας":
        start_date = max_date - timedelta(days=30)
    else:
        start_date = d[dt_col].min()

    filtered = d[(d[dt_col] >= start_date) & (d[dt_col] <= max_date)].copy()
    return filtered, start_date, max_date


def get_wind_info_16(deg):
    if deg is None or pd.isna(deg):
        return ("—", "—")
    idx = int(((float(deg) % 360.0) + 11.25) // 22.5) % 16
    return WIND_SECTORS_16[idx]


def speed_to_beaufort(speed_ms):
    """Μετατρέπει την ταχύτητα ανέμου από m/s στην κλίμακα Μποφόρ (0-12)."""
    if speed_ms is None or pd.isna(speed_ms):
        return pd.NA
    v = float(speed_ms)
    thresholds = [0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.7]
    for bft, limit in enumerate(thresholds):
        if v < limit:
            return bft
    return 12


def compute_dew_point_c(temp_c, rh_pct):
    """Υπολογίζει το σημείο δρόσου (°C) με προσέγγιση Magnus."""
    if temp_c is None or rh_pct is None or pd.isna(temp_c) or pd.isna(rh_pct):
        return float("nan")
    rh = max(1.0, min(100.0, float(rh_pct)))
    t = float(temp_c)
    a, b = 17.625, 243.04
    gamma = (a * t / (b + t)) + math.log(rh / 100.0)
    return (b * gamma) / (a - gamma)


def enrich_weather_df(df_in: pd.DataFrame) -> pd.DataFrame:
    df_out = df_in.copy()
    numeric_cols = [
        "Temperature",
        "Humidity",
        "DewPoint",
        "WindSpeed",
        "WindDirection",
    ]
    for col in numeric_cols:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(
                df_out[col]
                .astype(str)
                .str.strip()
                .str.replace(",", ".", regex=False),
                errors="coerce",
            )

    df_out["Time_dt"] = parse_dates_safe(df_out["Time"])
    df_out = df_out.dropna(subset=["Time_dt"]).sort_values("Time_dt")

    if "WindDirection" in df_out.columns:
        wind_parsed = df_out["WindDirection"].apply(get_wind_info_16)
        df_out["Κατεύθυνση"] = wind_parsed.apply(lambda x: x[0])
        df_out["Άνεμος"] = wind_parsed.apply(lambda x: x[1])

    if "WindSpeed" in df_out.columns:
        df_out["Μποφόρ"] = (
            df_out["WindSpeed"].apply(speed_to_beaufort).astype("Int64")
        )

    return df_out


def get_current_marker_row(df_chart: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Επιστρέφει τη γραμμή που αντιστοιχεί στο 'τώρα' για τα γραφήματα."""
    if df_chart.empty:
        return df_chart
    if mode == "csv":
        return df_chart.iloc[[-1]]
    now_dt = datetime.now()
    closest_idx = (df_chart["Time"] - now_dt).abs().idxmin()
    return df_chart.loc[[closest_idx]]


def περιγραφη_ακροτατου(df_win, στήλη="Temperature", λειτουργία="max"):
    """Βρίσκει το ακρότατο, συνοψίζει την πρώτη εμφάνιση και επιστρέφει όλες τις γραμμές."""
    if λειτουργία == "max":
        τιμή = float(df_win[στήλη].max())
    else:
        τιμή = float(df_win[στήλη].min())

    γραμμές = df_win[(df_win[στήλη] - τιμή).abs() < 1e-9].sort_values("Time_dt")
    πρώτη_ημ = pd.Timestamp(γραμμές.iloc[0]["Time_dt"]).strftime(
        "%d/%m/%Y %H:%M"
    )

    if len(γραμμές) == 1:
        delta_txt = f"Εμφάνιση: {πρώτη_ημ}"
    else:
        delta_txt = f"Πρώτη: {πρώτη_ημ} ({len(γραμμές)} εμφανίσεις)"

    return τιμή, delta_txt, γραμμές


def ολες_οι_ημερομηνιες_ακροτατου(γραμμές):
    """Επιστρέφει όλες τις ημερομηνίες/ώρες που εμφανίστηκε η ακραία τιμή."""
    ημερομηνίες = (
        pd.to_datetime(γραμμές["Time_dt"])
        .dt.strftime("%d/%m/%Y %H:%M")
        .tolist()
    )
    return " | ".join(ημερομηνίες)


def render_freshness_indicator(latest_dt: pd.Timestamp) -> None:
    """Εμφανίζει αν ο τοπικός καταγραφέας CSV είναι ζωντανός ή καθυστερημένος."""
    age_min = (datetime.now() - pd.Timestamp(latest_dt)).total_seconds() / 60
    if age_min <= 30:
        st.success(f"🟢 Καταγραφέας ενεργός (τελευταία μέτρηση πριν {int(age_min)} λεπτά)")
    elif age_min <= 90:
        st.warning(f"🟡 Καθυστέρηση καταγραφής (τελευταία μέτρηση πριν {int(age_min)} λεπτά)")
    else:
        st.error(f"🔴 Ο καταγραφέας έχει σταματήσει (τελευταία μέτρηση πριν {age_min / 60:.1f} ώρες)")


@st.cache_data(show_spinner=False)
def load_and_prepare_weather_csv(path: str, mtime: float, size: int):
    """Διαβάζει και καθαρίζει το CSV μόνο όταν αλλάξουν mtime ή size."""
    df_loaded = None
    for _ in range(3):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                first_line = f.readline().strip()

            has_header = first_line.lower().startswith("time;")
            if has_header:
                df_loaded = pd.read_csv(path, sep=";", encoding="utf-8-sig")
            else:
                df_loaded = pd.read_csv(
                    path,
                    sep=";",
                    encoding="utf-8-sig",
                    header=None,
                    names=EXPECTED_COLS,
                )
            break
        except PermissionError:
            time.sleep(0.5)

    if df_loaded is None or df_loaded.empty:
        return df_loaded, 0

    if "Time" not in df_loaded.columns:
        return df_loaded, len(df_loaded)

    raw_row_count = len(df_loaded)
    return enrich_weather_df(df_loaded), raw_row_count


@st.cache_data(ttl=300, show_spinner=False)
def fetch_met_no_dataframe(lat: float, lon: float):
    """Φέρνει ζωντανά δεδομένα/πρόγνωση από το MET Norway API για Χανιώτη ή Τσοτύλι."""
    url = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
    resp = requests.get(
        url,
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=_safe_ascii_headers(MET_NO_HEADERS),
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()

    timeseries = payload.get("properties", {}).get("timeseries", [])
    rows = []
    for item in timeseries:
        ts_utc = pd.to_datetime(item.get("time"), utc=True, errors="coerce")
        if pd.isna(ts_utc):
            continue
        ts_local = ts_utc.tz_convert("Europe/Athens").tz_localize(None)
        details = item.get("data", {}).get("instant", {}).get("details", {})

        temp = details.get("air_temperature")
        hum = details.get("relative_humidity")
        dew = details.get("dew_point_temperature")
        if dew is None:
            dew = compute_dew_point_c(temp, hum)

        rows.append(
            {
                "Time": ts_local.strftime("%d/%m/%Y %H:%M:%S"),
                "Temperature": temp,
                "Humidity": hum,
                "DewPoint": dew,
                "WindSpeed": details.get("wind_speed"),
                "WindDirection": details.get("wind_from_direction"),
            }
        )

    if not rows:
        return pd.DataFrame(columns=EXPECTED_COLS), 0

    df_api = pd.DataFrame(rows)
    return enrich_weather_df(df_api), len(df_api)


def render_forecast_snapshots_history(station_key: str, station_label: str):
    """Εμφανίζει ιστορικό αποθηκευμένων προγνώσεων (snapshots) από το forecast_snapshots.csv."""
    st.markdown("---")
    st.subheader(f"🕒 Ιστορικό Προγνώσεων (Snapshots) — {station_label}")

    if not os.path.exists(FORECAST_SNAPSHOTS_CSV):
        st.info(
            f"Δεν βρέθηκε ακόμη το αρχείο `{FORECAST_SNAPSHOTS_CSV}`. "
            "Τρέξε το `log_forecasts.py` για να μαζεύονται snapshots."
        )
        return

    try:
        snap = pd.read_csv(FORECAST_SNAPSHOTS_CSV, sep=";", encoding="utf-8-sig")
    except Exception:
        snap = pd.read_csv(FORECAST_SNAPSHOTS_CSV, encoding="utf-8-sig")

    if snap.empty:
        st.info("Το αρχείο `forecast_snapshots.csv` είναι κενό.")
        return

    col_map = {c.lower().strip(): c for c in snap.columns}
    station_col = (
        col_map.get("station")
        or col_map.get("station_key")
        or col_map.get("σταθμος")
    )
    if station_col:
        sub = snap[
            snap[station_col].astype(str).str.lower().str.strip() == station_key.lower()
        ].copy()
    else:
        sub = snap.copy()

    if sub.empty:
        st.info(f"Δεν υπάρχουν ακόμη snapshots για τον σταθμό «{station_label}».")
        return

    run_col = (
        col_map.get("run_time")
        or col_map.get("fetched_at")
        or col_map.get("timestamp")
    )
    target_col = (
        col_map.get("target_time")
        or col_map.get("forecast_time")
        or col_map.get("valid_time")
    )
    temp_col = col_map.get("temp_fc") or col_map.get("temperature") or col_map.get("temp")

    if run_col:
        sub["_run_dt"] = _to_ns_naive(sub[run_col])
    if target_col:
        sub["_target_dt"] = _to_ns_naive(sub[target_col])

    runs_count = int(sub["_run_dt"].nunique()) if run_col else len(sub)
    st.caption(
        f"Καταγεγραμμένες εγγραφές: {len(sub)} | Διαφορετικά runs: {runs_count}"
    )

    if temp_col and run_col:
        plot_df = sub.dropna(subset=["_run_dt"]).copy()
        plot_df["_temp_num"] = pd.to_numeric(
            plot_df[temp_col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        plot_df = plot_df.dropna(subset=["_temp_num"])
        if not plot_df.empty:
            if target_col and plot_df[target_col].nunique() <= 10:
                pivot = plot_df.pivot_table(
                    index="_run_dt",
                    columns=target_col,
                    values="_temp_num",
                    aggfunc="last",
                )
                fig_snap = px.line(
                    pivot,
                    labels={"_run_dt": "Ώρα Run", "value": "Θερμοκρασία (°C)"},
                    title="Εξέλιξη Πρόγνωσης ανά Run",
                )
                st.plotly_chart(fig_snap, width="stretch")
            else:
                daily_run = plot_df.groupby("_run_dt", as_index=False)["_temp_num"].mean()
                fig_snap = px.line(
                    daily_run,
                    x="_run_dt",
                    y="_temp_num",
                    labels={"_run_dt": "Ώρα Run", "_temp_num": "Μέση Πρόγνωση (°C)"},
                    title="Μέση Θερμοκρασία Πρόγνωσης ανά Run",
                )
                st.plotly_chart(fig_snap, width="stretch")

    drop_cols = [c for c in ["_run_dt", "_target_dt", "_temp_num"] if c in sub.columns]
    with st.expander("📄 Τελευταία snapshots (πίνακας)", expanded=False):
        st.dataframe(sub.drop(columns=drop_cols).tail(40), width="stretch", hide_index=True)


def render_forecast_verification_kozani(df_obs: pd.DataFrame):
    """Συγκρίνει αποθηκευμένα snapshots πρόγνωσης με τις πραγματικές μετρήσεις του CSV."""
    st.markdown("---")
    st.subheader(
        "🧪 Σύγκριση Πρόγνωσης (MET Norway) vs Πραγματικότητας (Κοζάνη)"
    )

    if not os.path.exists(FORECAST_SNAPSHOTS_CSV):
        st.info(
            f"Δεν βρέθηκε ακόμη το αρχείο `{FORECAST_SNAPSHOTS_CSV}`. "
            "Τρέξε ξεχωριστά το `log_forecasts.py` για να αρχίσουν να"
            " μαζεύονται snapshots."
        )
        return

    snap = pd.read_csv(FORECAST_SNAPSHOTS_CSV, sep=";", encoding="utf-8-sig")
    if "station" in snap.columns:
        snap = snap[snap["station"] == "kozani"].copy()
    if snap.empty:
        st.info("Δεν υπάρχουν ακόμη snapshots για την Κοζάνη.")
        return

    snap["target_dt"] = _to_ns_naive(snap["target_time"])
    snap["temp_fc"] = pd.to_numeric(snap["temp_fc"], errors="coerce")
    snap["lead_hours"] = pd.to_numeric(snap["lead_hours"], errors="coerce")
    snap = snap.dropna(subset=["target_dt", "temp_fc"]).sort_values("target_dt")

    obs = (
        df_obs[["Time_dt", "Temperature", "WindSpeed"]]
        .dropna(subset=["Time_dt"])
        .copy()
    )
    obs["Time_dt"] = _to_ns_naive(obs["Time_dt"])
    obs = obs.sort_values("Time_dt")

    merged = pd.merge_asof(
        snap,
        obs,
        left_on="target_dt",
        right_on="Time_dt",
        direction="nearest",
        tolerance=pd.Timedelta("45min"),
    ).dropna(subset=["Temperature"])

    if merged.empty:
        st.info(
            "Υπάρχουν snapshots, αλλά δεν έχουν συμπέσει ακόμη χρονικά με "
            "πραγματικές μετρήσεις (χρειάζονται μερικές ώρες/μέρες συλλογής)."
        )
        return

    merged["err_temp"] = merged["temp_fc"] - merged["Temperature"]
    merged["abs_err_temp"] = merged["err_temp"].abs()

    bins = [-1, 6, 12, 24, 48, 72, 120]
    labels = ["0-6h", "6-12h", "12-24h", "24-48h", "48-72h", "72-120h"]
    merged["horizon"] = pd.cut(merged["lead_hours"], bins=bins, labels=labels)

    summary = (
        merged.groupby("horizon", observed=False, as_index=False)
        .agg(
            Δείγματα=("err_temp", "count"),
            MAE_C=("abs_err_temp", "mean"),
            Bias_C=("err_temp", "mean"),
        )
    )
    summary = summary[summary["Δείγματα"] > 0].copy()
    summary["MAE_C"] = summary["MAE_C"].round(2)
    summary["Bias_C"] = summary["Bias_C"].round(2)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_err = px.bar(
            summary,
            x="horizon",
            y=["MAE_C", "Bias_C"],
            barmode="group",
            labels={
                "horizon": "Ορίζοντας Πρόγνωσης",
                "value": "°C",
                "variable": "Μετρική",
            },
            title="MAE & Bias Θερμοκρασίας ανά Ορίζοντα (Πρόγνωση - CSV)",
        )
        st.plotly_chart(fig_err, width="stretch")

    with c2:
        st.dataframe(
            summary.rename(
                columns={"MAE_C": "MAE (°C)", "Bias_C": "Bias (°C)"}
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("📄 Τελευταίες αντιστοιχίσεις (debug)", expanded=False):
        cols_show = [
            "run_time",
            "target_time",
            "lead_hours",
            "temp_fc",
            "Temperature",
            "err_temp",
        ]
        avail = [c for c in cols_show if c in merged.columns]
        st.dataframe(
            merged[avail]
            .tail(30)
            .rename(
                columns={
                    "temp_fc": "Πρόγνωση (°C)",
                    "Temperature": "CSV (°C)",
                    "err_temp": "Σφάλμα (°C)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# --- SIDEBAR: ΕΠΙΛΟΓΗ ΤΟΠΟΘΕΣΙΑΣ & ΡΥΘΜΙΣΕΙΣ ---
station_labels = {v["label"]: k for k, v in STATIONS.items()}
selected_label = st.sidebar.selectbox(
    "📍 Επιλογή Τοποθεσίας:",
    list(station_labels.keys()),
)
station_key = station_labels[selected_label]
station = STATIONS[station_key]

st.title(f"📊🏞️🛣️🌏 Ζωντανή Παρακολούθηση Καιρού (Live {station['label']})")
st.header("🌤️ Τελευταίες Μετρήσεις")
st.subheader("📈 Γραφήματα και Στατιστικά Δεδομένα")
st.markdown(
    f"Αυτό το dashboard εμφανίζει δεδομένα καιρού από την τοποθεσία"
    f" **{station['desc']}**. Τα δεδομένα ενημερώνονται αυτόματα ή όταν"
    " πατάς ανανέωση."
)
st.caption(
    "Σημείωση: Η Κοζάνη διαβάζει το τοπικό CSV (ιστορικό), ενώ η Χανιώτη και το"
    " Τσοτύλι αντλούν live πρόγνωση ~10 ημερών από το MET Norway API."
)

if station["mode"] == "csv":
    st.sidebar.success(f"📁 Αρχείο: {station['filename']}")
else:
    st.sidebar.info(
        f"🌐 Live API: ({station['lat']:.3f}, {station['lon']:.3f})"
    )
st.sidebar.caption(f"⏱️ Αυτόματος έλεγχος κάθε {POLL_SECONDS}s")

if st.sidebar.button("🔄 Ανανέωση τώρα"):
    st.cache_data.clear()
    for key in list(st.session_state.keys()):
        if key.startswith("weather_file_sig_"):
            del st.session_state[key]
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Ρυθμίσεις Γραφημάτων")

time_window = st.sidebar.selectbox(
    "Εμφάνιση δεδομένων για:",
    [
        "Τελευταίες 5 ημέρες",
        "Τελευταίος 1 μήνας",
        "Όλα τα διαθέσιμα δεδομένα (από Απρίλιο 2026)",
    ],
)

resample_option = st.sidebar.selectbox(
    "Ανάλυση / Μέσος Όρος:",
    [
        "Live (Πραγματικές Μετρήσεις)",
        "Ωριαίος Μ.Ο. (1h)",
        "12-ωρος Μ.Ο. (12h)",
        "Ημερήσιος Μ.Ο. (1D)",
    ],
)

resample_map = {
    "Live (Πραγματικές Μετρήσεις)": "RAW",
    "Ωριαίος Μ.Ο. (1h)": "1h",
    "12-ωρος Μ.Ο. (12h)": "12h",
    "Ημερήσιος Μ.Ο. (1D)": "1D",
}
selected_freq = resample_map[resample_option]


def prepare_chart_data(df_in, value_columns, freq, window_type):
    df_copy = df_in.copy()
    df_copy["Time"] = parse_dates_safe(df_copy["Time"])
    df_copy = df_copy.dropna(subset=["Time"]).sort_values("Time")

    if freq == "RAW":
        df_resampled = df_copy[["Time"] + value_columns].dropna(
            subset=value_columns
        )
    else:
        df_copy = df_copy.set_index("Time")
        df_resampled = (
            df_copy[value_columns]
            .resample(freq)
            .mean()
            .interpolate(method="time")
            .reset_index()
        )

    return filter_by_window(df_resampled, "Time", window_type)


@st.fragment(run_every=POLL_SECONDS)
def render_weather_dashboard(active_station_key: str, station_cfg: dict):
    mode = station_cfg["mode"]

    if mode == "csv":
        active_csv_file = station_cfg["path"]
        if not os.path.exists(active_csv_file):
            st.warning(
                f"⚠️ Δεν βρέθηκε το αρχείο στη διαδρομή: `{active_csv_file}`"
            )
            return

        file_size = os.path.getsize(active_csv_file)
        file_mtime = os.path.getmtime(active_csv_file)
        file_mtime_str = datetime.fromtimestamp(file_mtime).strftime(
            "%d/%m/%Y %H:%M:%S"
        )

        sig_key = f"weather_file_sig_{active_station_key}"
        current_sig = (file_mtime, file_size)
        if sig_key not in st.session_state:
            st.session_state[sig_key] = current_sig
        elif st.session_state[sig_key] != current_sig:
            st.session_state[sig_key] = current_sig
            st.rerun(scope="fragment")

        if file_size == 0:
            st.info("⏳ Το αρχείο είναι κενό (0 bytes). Αναμονή για δεδομένα...")
            return

        df, raw_rows = load_and_prepare_weather_csv(
            active_csv_file, file_mtime, file_size
        )
        source_caption = (
            f"📄 Μέγεθος: {file_size} bytes | Τελ. τροποποίηση: {file_mtime_str}"
        )
    else:
        try:
            df, raw_rows = fetch_met_no_dataframe(
                station_cfg["lat"], station_cfg["lon"]
            )
        except requests.RequestException as exc:
            st.error(f"❌ Σφάλμα κλήσης MET Norway API: {exc}")
            return
        source_caption = (
            f"🌐 Πηγή: MET Norway API (πρόγνωση, cache 5 min) | Συντεταγμένες:"
            f" {station_cfg['lat']:.3f}, {station_cfg['lon']:.3f}"
        )

    if df is None or df.empty:
        st.warning("⚠️ Δεν υπάρχουν διαθέσιμες γραμμές δεδομένων.")
        return

    if "Time" not in df.columns:
        st.error(
            f"❌ Λείπει η στήλη `Time`. Βρέθηκαν στήλες: {list(df.columns)}"
        )
        return

    if mode == "csv":
        latest_row = df.iloc[-1]
        recent_df = df.drop(columns=["Time_dt"]).tail(5)
    else:
        now_dt = datetime.now()
        closest_idx = (df["Time_dt"] - now_dt).abs().idxmin()
        latest_row = df.loc[closest_idx]
        recent_df = df.drop(columns=["Time_dt"]).head(5)

    min_dt_str = df["Time_dt"].min().strftime("%d/%m/%Y %H:%M")
    max_dt_str = df["Time_dt"].max().strftime("%d/%m/%Y %H:%M")
    current_ts_str = pd.Timestamp(latest_row["Time_dt"]).strftime("%d/%m/%Y %H:%M")

    if mode == "csv":
        render_freshness_indicator(latest_row["Time_dt"])

    st.caption(
        f"{source_caption} | Έγκυρες γραμμές: {len(df)} / {raw_rows} | "
        f"Εύρος δεδομένων: {min_dt_str} έως {max_dt_str} | "
        f"Εμφανιζόμενη τρέχουσα μέτρηση: {current_ts_str}"
    )

    if "Temperature" in df.columns:
        curr_temp = latest_row["Temperature"]
        if pd.notna(curr_temp) and curr_temp < 0:
            st.markdown(
                "<p style='color: blue; font-size: 28px;'>⚠️ Προσοχή: Η"
                f" θερμοκρασία είναι κάτω από το μηδέν ({curr_temp:.1f}"
                " °C)!</p>",
                unsafe_allow_html=True,
            )

    st.subheader(
        "📌 Τελευταίες Μετρήσεις"
        if mode == "csv"
        else "📌 Προσεχείς Μετρήσεις (Πρόγνωση)"
    )
    st.dataframe(recent_df, width="stretch", hide_index=True)

    # --- ΤΡΕΧΩΝ ΑΝΕΜΟΣ ---
    if "WindDirection" in df.columns and "WindSpeed" in df.columns:
        st.subheader("🧭 Τρέχων Άνεμος")
        wcol1, wcol2, wcol3, wcol4 = st.columns(4)
        with wcol1:
            st.metric("Κατεύθυνση", latest_row.get("Κατεύθυνση", "—"))
        with wcol2:
            st.metric("Όνομα Ανέμου", latest_row.get("Άνεμος", "—"))
        with wcol3:
            spd = latest_row["WindSpeed"]
            st.metric(
                "Ταχύτητα Ανέμου",
                f"{spd:.1f} m/s" if pd.notna(spd) else "—",
            )
        with wcol4:
            bft = latest_row.get("Μποφόρ", pd.NA)
            st.metric(
                "Ένταση (Μποφόρ)",
                f"{int(bft)} Bft" if pd.notna(bft) else "—",
            )

    # --- ΔΕΙΚΤΗΣ DEW POINT SPREAD ---
    if "Temperature" in df.columns and "DewPoint" in df.columns:
        curr_temp = latest_row["Temperature"]
        curr_dew = latest_row["DewPoint"]

        if pd.notna(curr_temp) and pd.notna(curr_dew):
            spread = round(curr_temp - curr_dew, 2)
            st.subheader("🌫️ Δείκτης Ομίχλης & Παγετού (Dew Point Spread)")
            col1, col2 = st.columns([1, 2])

            with col1:
                st.metric(
                    label="Απόσταση από Σημείο Δρόσου (T - Td)",
                    value=f"{spread:.1f} °C",
                    delta=f"T: {curr_temp:.1f}°C | Td: {curr_dew:.1f}°C",
                    delta_color="off",
                )

            with col2:
                if spread <= 1.5 and curr_temp <= 0.0:
                    st.error(
                        "❄️ **ΚΙΝΔΥΝΟΣ ΠΑΓΕΤΟΥ / ΠΑΧΝΗΣ:** Η θερμοκρασία είναι υπό"
                        " το μηδέν και ο αέρας είναι κορεσμένος (T ≈ Td)."
                    )
                elif spread <= 1.5:
                    st.warning(
                        "🌫️ **ΥΨΗΛΗ ΠΙΘΑΝΟΤΗΤΑ ΟΜΙΧΛΗΣ / ΔΡΟΣΟΥ:** Οι καμπύλες"
                        " θερμοκρασίας και σημείου δρόσου σχεδόν ταυτίζονται."
                    )
                elif spread <= 3.0:
                    st.info(
                        "⚠️ **ΑΥΞΗΜΕΝΗ ΥΓΡΑΣΙΑ:** Ο αέρας πλησιάζει στον κορεσμό."
                        " Πιθανή ομίχλη τις βραδινές/πρωινές ώρες."
                    )
                else:
                    st.success(
                        "✅ **ΚΑΝΟΝΙΚΕΣ ΣΥΝΘΗΚΕΣ:** Αρκετή απόσταση από το σημείο"
                        " κορεσμού — χαμηλή πιθανότητα ομίχλης."
                    )

    # --- ΘΕΡΜΟΚΡΑΣΙΑ & ΣΗΜΕΙΟ ΔΡΟΣΟΥ ---
    st.subheader(
        "📈 Διάγραμμα Θερμοκρασίας & Σημείου Δρόσου (°C) -"
        f" [{resample_option}]"
    )
    chart_start_d, chart_end_d = None, None
    if "Temperature" in df.columns and "DewPoint" in df.columns:
        df_temp, start_d, end_d = prepare_chart_data(
            df, ["Temperature", "DewPoint"], selected_freq, time_window
        )
        chart_start_d, chart_end_d = start_d, end_d

        df_temp_raw_win, win_start, win_end = filter_by_window(
            df.dropna(subset=["Temperature", "Time_dt"]), "Time_dt", time_window
        )

        if not df_temp_raw_win.empty:
            max_temp, delta_max, γραμμές_μεγιστης = περιγραφη_ακροτατου(
                df_temp_raw_win, "Temperature", "max"
            )
            min_temp, delta_min, γραμμές_ελαχιστης = περιγραφη_ακροτατου(
                df_temp_raw_win, "Temperature", "min"
            )
            mean_temp = float(df_temp_raw_win["Temperature"].mean())

            tcol1, tcol2, tcol3 = st.columns(3)
            with tcol1:
                st.metric(
                    "🔥 Μέγιστη Θερμοκρασία",
                    f"{max_temp:.1f} °C",
                    delta=delta_max,
                    delta_color="off",
                )
                st.caption("Όλες οι ημερομηνίες εμφάνισης:")
                st.code(
                    ολες_οι_ημερομηνιες_ακροτατου(γραμμές_μεγιστης),
                    language="text",
                )
            with tcol2:
                st.metric(
                    "❄️ Ελάχιστη Θερμοκρασία",
                    f"{min_temp:.1f} °C",
                    delta=delta_min,
                    delta_color="off",
                )
                st.caption("Όλες οι ημερομηνίες εμφάνισης:")
                st.code(
                    ολες_οι_ημερομηνιες_ακροτατου(γραμμές_ελαχιστης),
                    language="text",
                )
            with tcol3:
                st.metric(
                    "📊 Μέση Θερμοκρασία (Μ.Ο.)",
                    f"{mean_temp:.1f} °C",
                    delta=(
                        f"{win_start.strftime('%d/%m/%Y')} —"
                        f" {win_end.strftime('%d/%m/%Y')}"
                    ),
                    delta_color="off",
                )

            with st.expander(
                "🔎 Όλες οι γραμμές με τη μέγιστη θερμοκρασία"
                f" ({max_temp:.1f} °C — {len(γραμμές_μεγιστης)} γραμμές)",
                expanded=False,
            ):
                st.dataframe(
                    γραμμές_μεγιστης.drop(columns=["Time_dt"]),
                    width="stretch",
                    hide_index=True,
                )

            period_choice = st.selectbox(
                "Περίοδος σύνοψης θερμοκρασίας:",
                ["Ανά Ημέρα", "Ανά Μήνα"],
                key=f"period_choice_{active_station_key}",
            )
            df_period = df_temp_raw_win.copy()
            if period_choice == "Ανά Ημέρα":
                df_period["Περίοδος"] = df_period["Time_dt"].dt.strftime("%Y-%m-%d")
            else:
                df_period["Περίοδος"] = df_period["Time_dt"].dt.strftime("%Y-%m")

            temp_summary = (
                df_period.groupby("Περίοδος", as_index=False)["Temperature"]
                .agg(
                    Μέγιστη_C="max",
                    Ελάχιστη_C="min",
                    Μέσος_Όρος_C="mean",
                    Μετρήσεις="count",
                )
                .sort_values("Περίοδος", ascending=False)
            )
            temp_summary["Μέγιστη_C"] = temp_summary["Μέγιστη_C"].round(1)
            temp_summary["Ελάχιστη_C"] = temp_summary["Ελάχιστη_C"].round(1)
            temp_summary["Μέσος_Όρος_C"] = temp_summary["Μέσος_Όρος_C"].round(1)

            with st.expander(
                "📋 Πίνακας Θερμοκρασίας"
                f" ({period_choice}: Μέγιστη / Ελάχιστη / Μ.Ο.)",
                expanded=False,
            ):
                st.dataframe(
                    temp_summary.rename(
                        columns={
                            "Μέγιστη_C": "Μέγιστη (°C)",
                            "Ελάχιστη_C": "Ελάχιστη (°C)",
                            "Μέσος_Όρος_C": "Μέσος Όρος (°C)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        if not df_temp.empty:
            df_temp_melted = df_temp.melt(
                id_vars=["Time"],
                value_vars=["Temperature", "DewPoint"],
                var_name="Μέτρηση",
                value_name="Τιμή (°C)",
            )
            fig_temp = px.line(
                df_temp_melted,
                x="Time",
                y="Τιμή (°C)",
                color="Μέτρηση",
                labels={"Time": "Χρόνος", "Τιμή (°C)": "°C"},
            )
            fig_temp.update_xaxes(range=[start_d, end_d])

            df_latest_melted = get_current_marker_row(df_temp, mode).melt(
                id_vars=["Time"],
                value_vars=["Temperature", "DewPoint"],
                var_name="Μέτρηση",
                value_name="Τιμή (°C)",
            )
            fig_temp.add_scatter(
                x=df_latest_melted["Time"],
                y=df_latest_melted["Τιμή (°C)"],
                mode="markers",
                marker=dict(
                    size=12,
                    symbol="circle",
                    line=dict(width=2, color="white"),
                ),
                name="Τρέχουσα Live Τιμή",
            )
            st.plotly_chart(fig_temp, width="stretch")

    # --- ΤΑΧΥΤΗΤΑ ΑΝΕΜΟΥ ---
    st.subheader(f"💨 Διάγραμμα Ταχύτητας Ανέμου (m/s) - [{resample_option}]")
    if "WindSpeed" in df.columns:
        df_wind, start_d, end_d = prepare_chart_data(
            df, ["WindSpeed"], selected_freq, time_window
        )
        if chart_start_d is None:
            chart_start_d, chart_end_d = start_d, end_d
        if not df_wind.empty:
            fig_wind = px.line(
                df_wind,
                x="Time",
                y="WindSpeed",
                labels={"Time": "Χρόνος", "WindSpeed": "m/s"},
            )
            fig_wind.update_xaxes(range=[start_d, end_d])
            wind_marker_df = get_current_marker_row(df_wind, mode)
            fig_wind.add_scatter(
                x=wind_marker_df["Time"],
                y=wind_marker_df["WindSpeed"],
                mode="markers",
                marker=dict(
                    size=12,
                    color="red",
                    symbol="diamond",
                    line=dict(width=2, color="white"),
                ),
                name="Live WindSpeed",
                showlegend=False,
            )
            st.plotly_chart(fig_wind, width="stretch")

    # --- ΠΟΛΙΚΟ ΔΙΑΓΡΑΜΜΑ ΑΝΕΜΟΥ & ΠΟΣΟΣΤΑ ΚΑΤΕΥΘΥΝΣΕΩΝ ---
    st.subheader("🧭 Πολικό Διάγραμμα Ανέμου & Ποσοστά Κατευθύνσεων")
    if "WindDirection" in df.columns and "WindSpeed" in df.columns:
        df_polar = df.dropna(subset=["Time_dt", "WindSpeed", "WindDirection"]).copy()
        if chart_start_d is not None and chart_end_d is not None:
            df_polar = df_polar[
                (df_polar["Time_dt"] >= chart_start_d)
                & (df_polar["Time_dt"] <= chart_end_d)
            ]

        if not df_polar.empty:
            wind_stats = df_polar.groupby(
                ["Κατεύθυνση", "Άνεμος"], as_index=False
            ).agg(
                Μετρήσεις=("WindDirection", "count"),
                Μέση_Ταχύτητα=("WindSpeed", "mean"),
            )
            total_wind_obs = wind_stats["Μετρήσεις"].sum()
            wind_stats["Ποσοστό (%)"] = (
                wind_stats["Μετρήσεις"] / total_wind_obs * 100
            ).round(1)
            wind_stats["Μέση_Ταχύτητα"] = wind_stats["Μέση_Ταχύτητα"].round(2)
            wind_stats = wind_stats.sort_values(
                "Ποσοστό (%)", ascending=False
            ).reset_index(drop=True)

            pct_map = dict(
                zip(wind_stats["Κατεύθυνση"], wind_stats["Ποσοστό (%)"])
            )
            df_polar["Ποσοστό (%)"] = df_polar["Κατεύθυνση"].map(pct_map)

            fig_polar = px.scatter_polar(
                df_polar,
                r="WindSpeed",
                theta="WindDirection",
                color="WindSpeed",
                color_continuous_scale="Viridis",
                hover_data=["Time", "Κατεύθυνση", "Άνεμος", "Ποσοστό (%)"],
                title="Ανεμολογικό Ραντάρ (Μετρήσεις Παραθύρου)",
            )

            tick_vals_16 = [i * 22.5 for i in range(16)]
            tick_text_16 = [
                f"<b>{name}</b><br><b>{code}</b>" for code, name in WIND_SECTORS_16
            ]

            fig_polar.update_layout(
                height=920,
                margin=dict(t=120, b=120, l=180, r=180),
                polar=dict(
                    domain=dict(x=[0.18, 0.82], y=[0.10, 0.90]),
                    angularaxis=dict(
                        direction="clockwise",
                        period=360,
                        tickmode="array",
                        tickvals=tick_vals_16,
                        ticktext=tick_text_16,
                        tickfont=dict(size=20, color="black"),
                    ),
                ),
            )

            if mode == "csv":
                df_polar_latest = df_polar.iloc[[-1]]
            else:
                closest_polar_idx = (
                    (df_polar["Time_dt"] - datetime.now()).abs().idxmin()
                )
                df_polar_latest = df_polar.loc[[closest_polar_idx]]

            fig_polar.add_scatterpolar(
                r=df_polar_latest["WindSpeed"],
                theta=df_polar_latest["WindDirection"],
                mode="markers",
                marker=dict(
                    size=16,
                    color="red",
                    symbol="diamond",
                    line=dict(width=2, color="white"),
                ),
                name="Τρέχων Άνεμος",
            )
            st.plotly_chart(fig_polar, width="stretch")

            with st.expander("📊 Πίνακας Κατανομής Κατευθύνσεων Ανέμου", expanded=False):
                st.dataframe(wind_stats, width="stretch", hide_index=True)

    # --- ΙΣΤΟΡΙΚΟ SNAPSHOTS ΓΙΑ ΟΛΟΥΣ ΤΟΥΣ ΣΤΑΘΜΟΥΣ ---
    render_forecast_snapshots_history(active_station_key, station_cfg["label"])

    # --- ΕΠΑΛΗΘΕΥΣΗ ΠΡΟΓΝΩΣΗΣ VS ΠΡΑΓΜΑΤΙΚΟΤΗΤΑΣ (ΚΟΖΑΝΗ) ---
    if active_station_key == "kozani" and mode == "csv":
        render_forecast_verification_kozani(df)


render_weather_dashboard(station_key, station)
