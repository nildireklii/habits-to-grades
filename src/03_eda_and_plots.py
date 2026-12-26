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
plt.rcParams["figure.figsize"] = (11, 6)


def run_eda():
    if not DATA_PATH.exists():
        print(f"[ERROR] {DATA_PATH} bulunamadı.")
        return

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    print("=== MASTER DATASET HAM ÖZET ===")
    print(f"Satır sayısı: {len(df)} | Tarih aralığı: {df['date'].min().date()} -> {df['date'].max().date()}\n")

    # ------------------------------------------
    # 1. UYGULAMA BAZLI EKRAN SÜRESİ (Twitter dahil)
    # ------------------------------------------
    if "app" in df.columns and "minutes" in df.columns:
        app_totals = (
            df.dropna(subset=["app"])
            .groupby("app")["minutes"]
            .sum()
            .sort_values(ascending=False)
            .head(12)
            / 60.0
        )
        if not app_totals.empty:
            print("--- En Çok Kullanılan İlk 12 Uygulama (Toplam Saat) ---")
            print(app_totals.round(2))
            print()

            plt.figure(figsize=(10, 6))
            sns.barplot(x=app_totals.values, y=app_totals.index, hue=app_totals.index, palette="viridis", legend=False)
            plt.xlabel("Toplam Kullanım Süresi (Saat)")
            plt.ylabel("Uygulama")
            plt.title("En Çok Kullanılan Uygulamalar (Toplam Ekran Süresi)")
            plt.tight_layout()
            out_app = FIG_DIR / "screen_time_by_app.png"
            plt.savefig(out_app, dpi=150)
            plt.close()
            print(f"[OK] Grafik kaydedildi: {out_app}")

        # Günlük uygulama bazlı pivot (en çok kullanılan ilk 5 uygulama)
        top_apps = app_totals.head(5).index.tolist()
        app_pivot = (
            df[df["app"].isin(top_apps)]
            .pivot_table(index="date", columns="app", values="minutes", aggfunc="sum", fill_value=0)
        )
        app_pivot.columns = [f"{str(c).lower().replace(' ', '_')}_min" for c in app_pivot.columns]

        total_st = df.groupby("date")["minutes"].sum().rename("total_screen_min")
    else:
        app_pivot = pd.DataFrame()
        total_st = pd.Series(dtype=float)

    # ------------------------------------------
    # 2. GERÇEK GÜNLÜK TABLO (Her gün = 1 satır)
    # ------------------------------------------
    daily_cols_first = [
        c for c in [
            "steps", "distance_km", "active_calories", "avg_heart_rate", "sleep_hours",
            "youtube_videos_watched", "youtube_late_night_videos",
            "calendar_event_count", "calendar_total_hours",
            "movies_watched", "avg_movie_rating", "is_ts_match_day",
            "grade_out_of_100"
        ] if c in df.columns
    ]
    daily_df = df.groupby("date")[daily_cols_first].first().reset_index()

    if not total_st.empty:
        daily_df = daily_df.merge(total_st, on="date", how="left")
    if not app_pivot.empty:
        daily_df = daily_df.merge(app_pivot.reset_index(), on="date", how="left")

    print(f"=== GÜNLÜK ÖZET TABLO ===")
    print(f"Benzersiz gün sayısı: {len(daily_df)} | Sütun sayısı: {len(daily_df.columns)}\n")

    # ------------------------------------------
    # 3. KORELASYON ISI HARİTASI (Twitter + Ekran Süresi + Sağlık + Notlar)
    # ------------------------------------------
    num_df = daily_df.select_dtypes(include=[np.number]).copy()
    corr = num_df.corr()

    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Günlük Alışkanlıklar, Ekran Süresi ve Notlar Korelasyon Matrisi")
    plt.tight_layout()
    out_corr = FIG_DIR / "correlation_heatmap.png"
    plt.savefig(out_corr, dpi=150)
    plt.close()
    print(f"[OK] Grafik kaydedildi: {out_corr}")

    # ------------------------------------------
    # 4. ZAMAN SERİSİ (Ekran Süresi, Uyku, YouTube, Twitter)
    # ------------------------------------------
    twitter_cols = [c for c in daily_df.columns if "twitter" in c or c == "x_min"]
    ts_cols = [c for c in ["total_screen_min", "sleep_hours", "steps", "youtube_videos_watched"] + twitter_cols if c in daily_df.columns]
    if ts_cols:
        fig, axes = plt.subplots(len(ts_cols), 1, figsize=(12, 2.8 * len(ts_cols)), sharex=True)
        if len(ts_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, ts_cols):
            ax.plot(daily_df["date"], daily_df[col], marker="o", markersize=3, linewidth=1.5)
            ax.set_ylabel(col)
            ax.set_title(f"{col} (Günlük Trend)")
        plt.xlabel("Tarih")
        plt.tight_layout()
        out_ts = FIG_DIR / "habits_over_time.png"
        plt.savefig(out_ts, dpi=150)
        plt.close()
        print(f"[OK] Grafik kaydedildi: {out_ts}")

    # ------------------------------------------
    # 5. TRABZONSPOR MAÇ GÜNÜ VS NORMAL GÜN (Tüm Önemli Metrikler)
    # ------------------------------------------
    if "is_ts_match_day" in daily_df.columns:
        cmp_cols = [
            c for c in ["total_screen_min", "sleep_hours", "steps", "youtube_videos_watched", "calendar_total_hours"] + twitter_cols
            if c in daily_df.columns
        ]
        if cmp_cols:
            grouped = daily_df.groupby("is_ts_match_day")[cmp_cols].mean().round(2)
            print("--- Trabzonspor Maç Günü (1) vs Normal Gün (0) Ortalamaları ---")
            print(grouped)
            print()

            fig, axes = plt.subplots(1, len(cmp_cols), figsize=(3.6 * len(cmp_cols), 5))
            if len(cmp_cols) == 1:
                axes = [axes]
            for ax, col in zip(axes, cmp_cols):
                sns.barplot(x="is_ts_match_day", y=col, data=daily_df, ax=ax, errorbar=None)
                ax.set_xticks([0, 1])
                ax.set_xticklabels(["Normal", "Maç Günü"])
                ax.set_title(col, fontsize=10)
                ax.set_xlabel("")
            plt.suptitle("Trabzonspor Maç Günlerinde Alışkanlık ve Ekran Süresi Karşılaştırması")
            plt.tight_layout()
            out_cmp = FIG_DIR / "match_day_comparison.png"
            plt.savefig(out_cmp, dpi=150)
            plt.close()
            print(f"[OK] Grafik kaydedildi: {out_cmp}")

    # ------------------------------------------
    # 6. AKADEMİK NOTLAR (grade_out_of_100) ÖZETİ
    # ------------------------------------------
    if "grade_out_of_100" in daily_df.columns:
        grades_df = daily_df.dropna(subset=["grade_out_of_100"])
        if not grades_df.empty:
            print(f"--- Not Kaydı Olan Gün Sayısı: {len(grades_df)} ---")
            print(grades_df[["date", "grade_out_of_100"] + [c for c in ["sleep_hours", "total_screen_min", "youtube_videos_watched"] + twitter_cols if c in grades_df.columns]])


if __name__ == "__main__":
    run_eda()
