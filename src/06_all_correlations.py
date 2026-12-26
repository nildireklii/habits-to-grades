from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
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


def benjamini_hochberg(p_values):
    """Apply Benjamini-Hochberg FDR correction for multiple hypothesis testing."""
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    order = np.argsort(p_values)
    ranked_p = p_values[order]
    adj_p = ranked_p * n / (np.arange(1, n + 1))
    adj_p = np.minimum.accumulate(adj_p[::-1])[::-1]
    adj_p = np.clip(adj_p, 0, 1)
    result = np.empty_like(adj_p)
    result[order] = adj_p
    return result


def main():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)

    # Keep ALL numeric columns (no manual feature deletion)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    print(f"[INFO] Computing ALL possible pairwise correlations across {len(num_cols)} numeric columns...")

    rows = []
    for col_x, col_y in combinations(num_cols, 2):
        # Pairwise deletion: do not zero-fill missing days
        sub = df[[col_x, col_y]].dropna()
        n = len(sub)
        if n < 3 or sub[col_x].nunique() < 2 or sub[col_y].nunique() < 2:
            continue

        r, p_val = stats.pearsonr(sub[col_x], sub[col_y])
        rho, p_spear = stats.spearmanr(sub[col_x], sub[col_y])

        cat_x = get_category(col_x)
        cat_y = get_category(col_y)

        rows.append({
            "feature_x": col_x,
            "feature_y": col_y,
            "category_x": cat_x,
            "category_y": cat_y,
            "is_cross_source": bool(cat_x != cat_y),
            "n_days": n,
            "sample_size_ok": bool(n >= 15),
            "pearson_r": round(r, 4),
            "pearson_p": round(p_val, 5),
            "spearman_rho": round(rho, 4),
            "spearman_p": round(p_spear, 5),
            "significant_raw_p05": bool(p_val < 0.05),
        })

    res_df = pd.DataFrame(rows)
    res_df["pearson_p_fdr"] = np.round(benjamini_hochberg(res_df["pearson_p"].values), 5)
    res_df["significant_fdr_p05"] = res_df["pearson_p_fdr"] < 0.05

    res_df = res_df.sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    res_df.to_csv(OUT_PATH, index=False)

    print(f"[DONE] Saved ALL {len(res_df)} pairs to {OUT_PATH}")
    print(f"       Cross-source pairs              : {res_df['is_cross_source'].sum()}")
    print(f"       Same-source pairs               : {(~res_df['is_cross_source']).sum()}")
    print(f"       Raw significant (p < 0.05)      : {res_df['significant_raw_p05'].sum()}")
    print(f"       FDR-adjusted significant (<0.05): {res_df['significant_fdr_p05'].sum()}")
    print(f"       Well-powered (n >= 15 & FDR<.05): {(res_df['sample_size_ok'] & res_df['significant_fdr_p05']).sum()}")


if __name__ == "__main__":
    main()
