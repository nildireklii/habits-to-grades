from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

MASTER_PATH = Path("data/processed/master_dataset.csv")
SPOTIFY_PATH = Path("data/processed/spotify_daily.csv")
YOUTUBE_PATH = Path("data/processed/youtube_daily.csv")
OUT_REPORT = Path("reports/habits_to_grades_lag_analysis.csv")
OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)


def main():
    master = pd.read_csv(MASTER_PATH)
    spotify = pd.read_csv(SPOTIFY_PATH)
    youtube = pd.read_csv(YOUTUBE_PATH)

    # Remove old spotify_ and overlapping columns if re-running
    drop_cols = [
        c for c in master.columns
        if c.startswith("spotify_")
        or c in {"unique_artists", "unique_tracks", "skip_rate",
                 "youtube_videos_watched", "youtube_late_night_videos",
                 "genis_aile_videos_watched", "watched_genis_aile"}
    ]
    if drop_cols:
        master = master.drop(columns=drop_cols)

    # Left join keeps exact date range of master_dataset (starting 2026-09-28)
    merged = master.merge(spotify, on="date", how="left")
    merged = merged.merge(youtube, on="date", how="left")
    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(MASTER_PATH, index=False)
    print(f"[DONE] Merged Spotify & YouTube into {MASTER_PATH} ({len(merged)} rows, {len(merged.columns)} cols)")

    if "grade_out_of_100" not in merged.columns:
        print("[ERROR] grade_out_of_100 column not found in master_dataset.csv")
        return

    # Candidate habit features for habits-to-grades analysis
    habit_cols = [
        "total_screen_hours",
        "steps",
        "distance_km",
        "active_calories",
        "sleep_hours",
        "youtube_videos_watched",
        "youtube_late_night_videos",
        "genis_aile_videos_watched",
        "watched_genis_aile",
        "movies_watched",
        "is_ts_match_day",
        "ts_points",
        "spotify_hours",
        "spotify_night_hours",
        "unique_artists",
        "unique_tracks",
        "skip_rate",
    ]
    habit_cols = [c for c in habit_cols if c in merged.columns]

    rows = []
    for col in habit_cols:
        windows = {
            "same_day": merged[col],
            "lag_1d": merged[col].shift(1),
            "avg_prev_3d": merged[col].shift(1).rolling(3, min_periods=1).mean(),
            "avg_prev_7d": merged[col].shift(1).rolling(7, min_periods=2).mean(),
        }
        for w_name, series in windows.items():
            sub = pd.DataFrame({"x": series, "y": merged["grade_out_of_100"]}).dropna()
            n = len(sub)
            if n < 3 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
                continue
            r, p = stats.pearsonr(sub["x"], sub["y"])
            rho, p_spear = stats.spearmanr(sub["x"], sub["y"])
            rows.append({
                "habit": col,
                "window": w_name,
                "n_exams": n,
                "pearson_r": round(r, 4),
                "pearson_p": round(p, 4),
                "spearman_rho": round(rho, 4),
                "spearman_p": round(p_spear, 4),
            })

    res = pd.DataFrame(rows).sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    res.to_csv(OUT_REPORT, index=False)

    print(f"\n[DONE] Saved {len(res)} habits-to-grades lag correlations to {OUT_REPORT}\n")
    print(res.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
