from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/processed/master_dataset.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def check_correlation(col_x, col_y):
    df = pd.read_csv(DATA_PATH)
    if col_x not in df.columns or col_y not in df.columns:
        print(f"[ERROR] Column '{col_x}' or '{col_y}' not found.")
        return

    sub = df[[col_x, col_y]].dropna()
    if len(sub) < 3:
        print(f"[WARN] Not enough overlapping data (n={len(sub)}). At least 3 days required.")
        return

    r, p_val = stats.pearsonr(sub[col_x], sub[col_y])
    rho, p_spear = stats.spearmanr(sub[col_x], sub[col_y])

    print(f"\n=== CORRELATION RESULT: {col_x} vs {col_y} ===")
    print(f"Overlapping days (n): {len(sub)}")
    print(f"Pearson r  : {r:.3f} (p = {p_val:.4f})")
    print(f"Spearman ρ : {rho:.3f} (p = {p_spear:.4f})")

    if p_val < 0.05:
        direction = "POSITIVE" if r > 0 else "NEGATIVE"
        print(f"Conclusion : Statistically SIGNIFICANT {direction} correlation (p < 0.05).")
    else:
        print("Conclusion : NO statistically significant linear correlation (p >= 0.05).")

    # Save scatter plot with regression line
    plt.figure(figsize=(8, 6))
    sns.regplot(x=col_x, y=col_y, data=sub, scatter_kws={"alpha": 0.7}, line_kws={"color": "red"})
    plt.title(f"{col_x} vs {col_y}\n(r = {r:.2f}, p = {p_val:.4f}, n = {len(sub)})")
    plt.xlabel(col_x)
    plt.ylabel(col_y)
    plt.tight_layout()
    out_file = FIG_DIR / f"corr_{col_x}_vs_{col_y}.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"[OK] Plot saved: {out_file}\n")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    print("=== AVAILABLE NUMERIC HABIT COLUMNS ===")
    for i, c in enumerate(num_cols):
        print(f"[{i}] {c}")

    print("\nSelect two column numbers (e.g., movies_watched and app_letterboxd_hours):")
    idx1 = int(input("1st habit number: "))
    idx2 = int(input("2nd habit number: "))
    check_correlation(num_cols[idx1], num_cols[idx2])
