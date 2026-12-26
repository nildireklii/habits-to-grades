from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
from scipy import stats

DATA_PATH = Path("data/processed/master_dataset.csv")
OUT_PATH = Path("reports/all_pairwise_correlations.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_strength(r):
    abs_r = abs(r)
    if abs_r >= 0.7:
        return "Strong"
    elif abs_r >= 0.4:
        return "Moderate"
    elif abs_r >= 0.2:
        return "Weak"
    return "Very Weak / None"


def main():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)

    # Create binary helper columns if base columns exist
    if "movies_watched" in df.columns and "watched_movie" not in df.columns:
        df["watched_movie"] = (df["movies_watched"].fillna(0) > 0).astype(int)
    if "youtube_videos_watched" in df.columns and "watched_youtube" not in df.columns:
        df["watched_youtube"] = (df["youtube_videos_watched"].fillna(0) > 0).astype(int)
    if "youtube_late_night_videos" in df.columns and "watched_youtube_late" not in df.columns:
        df["watched_youtube_late"] = (df["youtube_late_night_videos"].fillna(0) > 0).astype(int)
    if "total_screen_hours" in df.columns and "has_screen_time_data" not in df.columns:
        df["has_screen_time_data"] = df["total_screen_hours"].notna().astype(int)

    # Core focus columns (excluding calendar noise)
    core_candidates = [
        "total_screen_hours",
        "youtube_videos_watched",
        "watched_youtube",
        "youtube_late_night_videos",
        "watched_youtube_late",
        "is_ts_match_day",
        "ts_points",
        "ts_goal_diff",
        "movies_watched",
        "watched_movie",
        "avg_movie_rating",
        "has_exam",
        "grade_out_of_100",
        "steps",
        "sleep_hours",
    ]
    focus_cols = [c for c in core_candidates if c in df.columns]

    # Add top 14 most-used apps by total hours
    app_cols = [c for c in df.columns if c.startswith("app_") and c.endswith("_hours")]
    if app_cols:
        top_apps = (
            df[app_cols]
            .sum(skipna=True)
            .sort_values(ascending=False)
            .head(14)
            .index.tolist()
        )
        focus_cols.extend([c for c in top_apps if c not in focus_cols])

    print(f"[INFO] Analyzing {len(focus_cols)} focused features ({len(focus_cols) * (len(focus_cols) - 1) // 2} pairs)...")

    rows = []
    for col_x, col_y in combinations(focus_cols, 2):
        # Pairwise deletion: only use days where BOTH features are recorded
        sub = df[[col_x, col_y]].dropna()
        n = len(sub)
        if n < 3:
            continue
        if sub[col_x].nunique() < 2 or sub[col_y].nunique() < 2:
            continue

        r, p_val = stats.pearsonr(sub[col_x], sub[col_y])
        rho, p_spear = stats.spearmanr(sub[col_x], sub[col_y])

        rows.append({
            "feature_x": col_x,
            "feature_y": col_y,
            "n_days": n,
            "pearson_r": round(r, 4),
            "pearson_p": round(p_val, 4),
            "spearman_rho": round(rho, 4),
            "spearman_p": round(p_spear, 4),
            "direction": "Positive" if r > 0 else "Negative",
            "strength": get_strength(r),
            "significant_p05": bool(p_val < 0.05),
        })

    if not rows:
        print("[WARN] No valid feature pairs found.")
        return

    res_df = pd.DataFrame(rows)
    res_df = res_df.sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_PATH, index=False)

    print(f"[DONE] Saved {len(res_df)} correlation pairs to {OUT_PATH}")
    print("\n--- TOP 10 STRONGEST CORRELATIONS ---")
    print(res_df[["feature_x", "feature_y", "n_days", "pearson_r", "pearson_p", "significant_p05"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
