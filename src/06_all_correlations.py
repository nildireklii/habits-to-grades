from pathlib import Path
from itertools import combinations
import pandas as pd
from scipy import stats

DATA_PATH = Path("data/processed/master_dataset.csv")
OUT_PATH = Path("reports/all_pairwise_correlations.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_category(col):
    if col.startswith("ts_") or col == "is_ts_match_day":
        return "trabzonspor"
    if col.startswith("app_") or col == "total_screen_hours":
        return "screen_time"
    if col.startswith("youtube"):
        return "youtube"
    if "movie" in col or col == "avg_movie_rating":
        return "letterboxd"
    if col in ("has_exam", "grade_out_of_100"):
        return "academic"
    return "health"


def main():
    df = pd.read_csv(DATA_PATH)

    # Sadece gerçekten anlamlı ana metrikler (kopya/türev sütunlar çıkarıldı)
    core_cols = [
        "total_screen_hours",
        "youtube_videos_watched",
        "youtube_late_night_videos",
        "is_ts_match_day",
        "ts_points",
        "movies_watched",
        "avg_movie_rating",
        "has_exam",
        "grade_out_of_100",
        "steps",
        "sleep_hours",
    ]
    focus_cols = [c for c in core_cols if c in df.columns]

    # En çok kullanılan top 14 uygulama
    app_cols = [c for c in df.columns if c.startswith("app_") and c.endswith("_hours")]
    if app_cols:
        top_apps = df[app_cols].sum(skipna=True).sort_values(ascending=False).head(14).index.tolist()
        focus_cols.extend([c for c in top_apps if c not in focus_cols])

    rows = []
    for col_x, col_y in combinations(focus_cols, 2):
        # Aynı kaynaktan gelen çiftleri ATLA (ör. ts_points vs is_ts_match_day, app_x vs app_y)
        if get_category(col_x) == get_category(col_y):
            continue

        sub = df[[col_x, col_y]].dropna()
        n = len(sub)
        if n < 5 or sub[col_x].nunique() < 2 or sub[col_y].nunique() < 2:
            continue

        r, p_val = stats.pearsonr(sub[col_x], sub[col_y])
        rho, p_spear = stats.spearmanr(sub[col_x], sub[col_y])

        rows.append({
            "feature_x": col_x,
            "feature_y": col_y,
            "category_x": get_category(col_x),
            "category_y": get_category(col_y),
            "n_days": n,
            "pearson_r": round(r, 4),
            "pearson_p": round(p_val, 4),
            "spearman_rho": round(rho, 4),
            "significant_p05": bool(p_val < 0.05),
        })

    res_df = pd.DataFrame(rows).sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_PATH, index=False)

    print(f"[DONE] Saved {len(res_df)} cross-source correlation pairs to {OUT_PATH}")
    print("\n--- TOP 10 MEANINGFUL CROSS-SOURCE CORRELATIONS ---")
    print(res_df[["feature_x", "feature_y", "n_days", "pearson_r", "pearson_p", "significant_p05"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
