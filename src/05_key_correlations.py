from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/processed/master_dataset.csv")
FIG_DIR = Path("reports/figures")
REPORTS_DIR = Path("reports")
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_corr_plot(df, col_x, col_y):
    sub = df[[col_x, col_y]].dropna()
    if len(sub) < 3:
        return None
    if sub[col_x].nunique() < 2 or sub[col_y].nunique() < 2:
        return None

    r, p_val = stats.pearsonr(sub[col_x], sub[col_y])
    rho, p_spear = stats.spearmanr(sub[col_x], sub[col_y])

    plt.figure(figsize=(8, 6))
    sns.regplot(x=col_x, y=col_y, data=sub, scatter_kws={"alpha": 0.7}, line_kws={"color": "red"})
    plt.title(f"{col_x} vs {col_y}\n(r = {r:.2f}, p = {p_val:.4f}, n = {len(sub)})")
    plt.xlabel(col_x)
    plt.ylabel(col_y)
    plt.tight_layout()

    out_file = FIG_DIR / f"corr_{col_x}_vs_{col_y}.png"
    plt.savefig(out_file, dpi=150)
    plt.close()

    return {
        "feature_x": col_x,
        "feature_y": col_y,
        "n_days": len(sub),
        "pearson_r": round(r, 4),
        "pearson_p": round(p_val, 4),
        "spearman_rho": round(rho, 4),
        "significant_p05": p_val < 0.05,
        "plot_path": str(out_file),
    }


def main():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    cols = set(df.columns)

    # Helper to find matching app columns dynamically
    def find_col(keyword):
        matches = [c for c in cols if keyword in c.lower() and c.startswith("app_")]
        return matches[0] if matches else None

    letterboxd_col = find_col("letterboxd")
    twitter_col = find_col("twitter") or find_col("x_hours")
    youtube_app_col = find_col("youtube")

    # Key habit pairs to plot automatically
    candidate_pairs = [
        ("movies_watched", letterboxd_col),
        ("total_screen_hours", "sleep_hours"),
        ("total_screen_hours", "grade_out_of_100"),
        ("sleep_hours", "grade_out_of_100"),
        ("youtube_late_night_videos", "sleep_hours"),
        ("youtube_videos_watched", youtube_app_col),
        (twitter_col, "sleep_hours"),
        (twitter_col, "total_screen_hours"),
        ("steps", "active_calories"),
        ("calendar_total_hours", "total_screen_hours"),
        ("is_ts_match_day", "total_screen_hours"),
        ("is_ts_match_day", "sleep_hours"),
    ]

    results = []
    for x, y in candidate_pairs:
        if x and y and x in cols and y in cols:
            res = save_corr_plot(df, x, y)
            if res:
                results.append(res)
                print(f"[OK] Saved plot: {res['plot_path']} (r={res['pearson_r']}, p={res['pearson_p']})")

    if results:
        res_df = pd.DataFrame(results).sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False)
        out_csv = REPORTS_DIR / "top_correlations.csv"
        res_df.to_csv(out_csv, index=False)
        print(f"\n[DONE] Saved summary table: {out_csv} ({len(res_df)} pairs)")
    else:
        print("[WARN] No valid pairs found to plot.")


if __name__ == "__main__":
    main()
