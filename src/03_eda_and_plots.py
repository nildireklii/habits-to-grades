from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CONFIGURATION
# ==========================================
DATA_PATH = Path("data/processed/master_dataset.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def run_eda():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} bulunamadı.")
        return

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    print(f"=== MASTER DATASET ÖZETİ ===")
    print(f"Satır (gün) sayısı: {len(df)}")
    print(f"Sütun sayısı: {len(df.columns)}")
    print(f"Tarih aralığı: {df['date'].min().date()} -> {df['date'].max().date()}\n")

    print("--- Sütun İsimleri ve Eksik Değer Sayıları ---")
    print(df.isna().sum())
    print()

    # Sayısal sütunları al
    num_df = df.select_dtypes(include=[np.number]).copy()
    if num_df.shape[1] < 2:
        print("[WARN] Korelasyon için yeterli sayısal sütun yok.")
        return

    print("--- Temel İstatistikler ---")
    print(num_df.describe().round(2))
    print()

    # 1. Korelasyon Isı Haritası
    corr = num_df.corr()
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Alışkanlıklar ve Performans Korelasyon Matrisi")
    plt.tight_layout()
    out_corr = FIG_DIR / "correlation_heatmap.png"
    plt.savefig(out_corr, dpi=150)
    plt.close()
    print(f"[OK] Grafik kaydedildi: {out_corr}")

    # 2. Zaman İçinde Temel Alışkanlıklar
    candidate_ts = [c for c in ["sleep_hours", "steps", "youtube_videos_watched", "calendar_total_hours"] if c in df.columns]
    if candidate_ts:
        fig, axes = plt.subplots(len(candidate_ts), 1, figsize=(12, 3 * len(candidate_ts)), sharex=True)
        if len(candidate_ts) == 1:
            axes = [axes]
        for ax, col in zip(axes, candidate_ts):
            ax.plot(df["date"], df[col], marker="o", markersize=3, linewidth=1.5)
            ax.set_ylabel(col)
            ax.set_title(f"{col} (Zaman Serisi)")
        plt.xlabel("Tarih")
        plt.tight_layout()
        out_ts = FIG_DIR / "habits_over_time.png"
        plt.savefig(out_ts, dpi=150)
        plt.close()
        print(f"[OK] Grafik kaydedildi: {out_ts}")

    # 3. Trabzonspor Maç Günü vs Normal Gün Karşılaştırması
    if "is_ts_match_day" in df.columns:
        compare_cols = [c for c in ["sleep_hours", "steps", "youtube_videos_watched", "youtube_late_night_videos"] if c in df.columns]
        if compare_cols:
            grouped = df.groupby("is_ts_match_day")[compare_cols].mean().round(2)
            print("--- Trabzonspor Maç Günü (1) vs Normal Gün (0) Ortalamaları ---")
            print(grouped)
            print()

            fig, axes = plt.subplots(1, len(compare_cols), figsize=(4 * len(compare_cols), 5))
            if len(compare_cols) == 1:
                axes = [axes]
            for ax, col in zip(axes, compare_cols):
                sns.barplot(x="is_ts_match_day", y=col, data=df, ax=ax, errorbar=None)
                ax.set_xticks([0, 1])
                ax.set_xticklabels(["Normal Gün", "Maç Günü"])
                ax.set_title(col)
                ax.set_xlabel("")
            plt.suptitle("Trabzonspor Maç Günlerinde Alışkanlık Karşılaştırması")
            plt.tight_layout()
            out_ts_cmp = FIG_DIR / "match_day_comparison.png"
            plt.savefig(out_ts_cmp, dpi=150)
            plt.close()
            print(f"[OK] Grafik kaydedildi: {out_ts_cmp}")


if __name__ == "__main__":
    run_eda()
