from pathlib import Path
import json
import pandas as pd

START_DATE = "2026-09-28"
OUT_PATH = Path("data/processed/spotify_daily.csv")


def find_spotify_json_files():
    raw_dir = Path("data/raw")
    patterns = [
        "**/Streaming_History_Audio_*.json",
        "**/StreamingHistory*.json",
    ]
    files = []
    for p in patterns:
        files.extend(raw_dir.glob(p))
    return sorted(set(files))


def load_records(files):
    records = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            if isinstance(data, list):
                records.extend(data)
    return records


def main():
    files = find_spotify_json_files()
    if not files:
        print("[ERROR] data/raw altında Spotify JSON dosyası bulunamadı.")
        return

    print(f"[INFO] {len(files)} Spotify JSON dosyası okunuyor...")
    records = load_records(files)
    df = pd.DataFrame(records)

    # Extended Streaming History (ts, ms_played) veya standart (endTime, msPlayed) desteği
    if "ts" in df.columns:
        df["dt"] = pd.to_datetime(df["ts"], utc=True, errors="coerce").dt.tz_convert("Europe/Istanbul")
        df["ms"] = pd.to_numeric(df["ms_played"], errors="coerce").fillna(0)
        df["artist"] = df.get("master_metadata_album_artist_name")
        df["track"] = df.get("master_metadata_track_name")
        df["skipped"] = df["skipped"].fillna(False).astype(bool) if "skipped" in df.columns else (df["ms"] < 30000)
    else:
        df["dt"] = pd.to_datetime(df["endTime"], errors="coerce")
        df["ms"] = pd.to_numeric(df["msPlayed"], errors="coerce").fillna(0)
        df["artist"] = df.get("artistName")
        df["track"] = df.get("trackName")
        df["skipped"] = df["ms"] < 30000

    df = df.dropna(subset=["dt"]).copy()
    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["dt"].dt.hour

    # Sadece proje dönemi: 28 Eylül 2026 ve sonrası
    before_count = len(df)
    df = df[df["date"] >= START_DATE].copy()
    print(f"[INFO] Tarih filtresi (>= {START_DATE}): {before_count} -> {len(df)} kayıt")

    if df.empty:
        print("[WARN] Seçilen tarih sonrasında kayıt bulunamadı.")
        return

    df["hours"] = df["ms"] / 3_600_000.0
    df["is_night"] = df["hour"].between(0, 4)  # 00:00 - 04:59
    df["night_hours"] = df["hours"].where(df["is_night"], 0.0)

    daily = (
        df.groupby("date")
        .agg(
            spotify_hours=("hours", "sum"),
            spotify_night_hours=("night_hours", "sum"),
            unique_artists=("artist", "nunique"),
            unique_tracks=("track", "nunique"),
            skip_rate=("skipped", "mean"),
        )
        .reset_index()
        .sort_values("date")
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT_PATH, index=False)
    print(f"[DONE] Kaydedildi: {OUT_PATH} ({len(daily)} gün)")
    print(daily.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
