from pathlib import Path
import json
import pandas as pd

SPOTIFY_DIR = Path("data/raw/Spotify Extended Streaming History")
OUT_PATH = Path("data/processed/spotify_daily.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(SPOTIFY_DIR.glob("Streaming_History_Audio_*.json"))
    if not files:
        print(f"[ERROR] No Audio JSON files found in {SPOTIFY_DIR}")
        return

    print(f"[INFO] Reading {len(files)} Spotify audio history files...")
    records = []
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            records.extend(json.load(fp))

    df = pd.DataFrame(records)
    print(f"[INFO] Total raw plays loaded: {len(df):,}")

    # Convert UTC timestamp to Istanbul local time
    ts = pd.to_datetime(df["ts"], utc=True).dt.tz_convert("Europe/Istanbul")
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["hour"] = ts.dt.hour
    df["ms_played"] = pd.to_numeric(df["ms_played"], errors="coerce").fillna(0)
    df["hours_played"] = df["ms_played"] / (1000 * 60 * 60)
    df["is_late_night"] = df["hour"].isin([0, 1, 2, 3, 4])
    df["skipped"] = df["skipped"].fillna(False).astype(bool)

    track_col = "spotify_track_uri" if "spotify_track_uri" in df.columns else "master_metadata_track_name"
    artist_col = "master_metadata_album_artist_name"

    daily = df.groupby("date").agg(
        spotify_hours=("hours_played", "sum"),
        spotify_plays=("ms_played", "count"),
        spotify_unique_tracks=(track_col, "nunique"),
        spotify_unique_artists=(artist_col, "nunique"),
        spotify_skip_rate=("skipped", "mean"),
    ).reset_index()

    late = (
        df[df["is_late_night"]]
        .groupby("date")["hours_played"]
        .sum()
        .reset_index()
        .rename(columns={"hours_played": "spotify_late_night_hours"})
    )

    daily = daily.merge(late, on="date", how="left")
    daily["spotify_late_night_hours"] = daily["spotify_late_night_hours"].fillna(0.0)

    for col in ["spotify_hours", "spotify_late_night_hours", "spotify_skip_rate"]:
        daily[col] = daily[col].round(4)

    daily = daily.sort_values("date").reset_index(drop=True)
    daily.to_csv(OUT_PATH, index=False)

    print(f"[DONE] Saved {len(daily)} days of Spotify data to {OUT_PATH}")
    print(f"       Date range: {daily['date'].min()} -> {daily['date'].max()}")


if __name__ == "__main__":
    main()
