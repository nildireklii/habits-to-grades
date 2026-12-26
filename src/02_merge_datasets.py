from pathlib import Path
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================
START_DATE = pd.to_datetime("2026-09-28").date()
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = PROCESSED_DIR / "master_dataset.csv"


def load_csv_if_exists(filename):
    path = PROCESSED_DIR / filename
    if not path.exists():
        print(f"[SKIP] {path} bulunamadı.")
        return None
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        df = df[df["date"] >= START_DATE]
    return df


def merge_all():
    print(f"--- Veri Setleri Birleştiriliyor (Başlangıç: {START_DATE}) ---")

    # 1. Temel takvim ekseni oluştur (28 Eylül 2026'dan en güncel tarihe kadar)
    all_dates = []
    files_to_check = [
        "apple_health_daily.csv",
        "calendar_events.csv",
        "letterboxd_watched.csv",
        "youtube_daily.csv",
        "screen_time_all_devices.csv",
        "trabzonspor_2026_27_all_matches.csv",
        "academic_grades.csv",
        "spotify_daily.csv",  # Geldiğinde otomatik dahil edilecek
    ]

    for fname in files_to_check:
        df_tmp = load_csv_if_exists(fname)
        if df_tmp is not None and "date" in df_tmp.columns and not df_tmp.empty:
            all_dates.extend(df_tmp["date"].dropna().tolist())

    if not all_dates:
        print("[ERROR] Birleştirilecek tarihli veri bulunamadı.")
        return

    max_date = max(all_dates)
    master = pd.DataFrame({"date": pd.date_range(start=START_DATE, end=max_date).date})

    # 2. Apple Health
    df_health = load_csv_if_exists("apple_health_daily.csv")
    if df_health is not None:
        master = master.merge(df_health, on="date", how="left")
        print(f"[OK] Apple Health eklendi ({len(df_health)} gün)")

    # 3. YouTube
    df_yt = load_csv_if_exists("youtube_daily.csv")
    if df_yt is not None:
        master = master.merge(df_yt, on="date", how="left")
        master["youtube_videos_watched"] = master["youtube_videos_watched"].fillna(0).astype(int)
        master["youtube_late_night_videos"] = master["youtube_late_night_videos"].fillna(0).astype(int)
        print(f"[OK] YouTube eklendi ({len(df_yt)} gün)")

    # 4. Calendar (günlük özet: etkinlik sayısı ve toplam süre)
    df_cal = load_csv_if_exists("calendar_events.csv")
    if df_cal is not None:
        cal_daily = df_cal.groupby("date").agg(
            calendar_event_count=("event_title", "count"),
            calendar_total_hours=("duration_hours", "sum"),
        ).reset_index()
        master = master.merge(cal_daily, on="date", how="left")
        master["calendar_event_count"] = master["calendar_event_count"].fillna(0).astype(int)
        master["calendar_total_hours"] = master["calendar_total_hours"].fillna(0.0).round(2)
        print(f"[OK] Takvim eklendi ({len(cal_daily)} gün)")

    # 5. Letterboxd (günlük özet: izlenen film sayısı ve ortalama puan)
    df_lb = load_csv_if_exists("letterboxd_watched.csv")
    if df_lb is not None:
        agg_dict = {"movies_watched": ("date", "count")}
        if "Rating" in df_lb.columns:
            agg_dict["avg_movie_rating"] = ("Rating", "mean")
        lb_daily = df_lb.groupby("date").agg(**agg_dict).reset_index()
        master = master.merge(lb_daily, on="date", how="left")
        master["movies_watched"] = master["movies_watched"].fillna(0).astype(int)
        print(f"[OK] Letterboxd eklendi ({len(lb_daily)} gün)")

    # 6. Screen Time
    df_st = load_csv_if_exists("screen_time_all_devices.csv")
    if df_st is not None and "date" in df_st.columns:
        master = master.merge(df_st, on="date", how="left")
        print(f"[OK] Screen Time eklendi ({len(df_st)} satır)")

    # 7. Trabzonspor Maçları
    df_ts = load_csv_if_exists("trabzonspor_2026_27_all_matches.csv")
    if df_ts is not None and "date" in df_ts.columns:
        df_ts["is_ts_match_day"] = 1
        master = master.merge(df_ts, on="date", how="left")
        master["is_ts_match_day"] = master["is_ts_match_day"].fillna(0).astype(int)
        print(f"[OK] Trabzonspor maçları eklendi ({len(df_ts)} maç)")

    # 8. Akademik Notlar
    df_grades = load_csv_if_exists("academic_grades.csv")
    if df_grades is not None and "date" in df_grades.columns:
        master = master.merge(df_grades, on="date", how="left")
        print(f"[OK] Akademik notlar eklendi ({len(df_grades)} kayıt)")

    # 9. Spotify (Geldiğinde otomatik eklenecek)
    df_sp = load_csv_if_exists("spotify_daily.csv")
    if df_sp is not None and "date" in df_sp.columns:
        master = master.merge(df_sp, on="date", how="left")
        print(f"[OK] Spotify eklendi ({len(df_sp)} gün)")

    # Kaydet
    master = master.sort_values("date").reset_index(drop=True)
    master.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[DONE] {OUTPUT_PATH} oluşturuldu! Toplam: {len(master)} gün, {len(master.columns)} sütun.")


if __name__ == "__main__":
    merge_all()
