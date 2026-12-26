from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
START_DATE = pd.to_datetime("2026-09-28").date()
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = PROCESSED_DIR / "master_dataset.csv"


def load_csv_if_exists(filename):
    path = PROCESSED_DIR / filename
    if not path.exists():
        print(f"[SKIP] {path} not found.")
        return None
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        df = df[df["date"] >= START_DATE]
    return df


def clean_col_name(text):
    return (
        str(text).strip().lower()
        .replace(" ", "_").replace("-", "_").replace("/", "_")
        .replace("(", "").replace(")", "").replace(".", "")
    )


def merge_all():
    print(f"--- Building Daily Master Dataset (Start Date: {START_DATE}) ---")

    files_to_check = [
        "apple_health_daily.csv",
        "calendar_events.csv",
        "letterboxd_watched.csv",
        "youtube_daily.csv",
        "screen_time_all_devices.csv",
        "trabzonspor_2026_27_all_matches.csv",
        "academic_grades.csv",
        "spotify_daily.csv",  # Will be automatically included once available
    ]

    all_dates = []
    for fname in files_to_check:
        df_tmp = load_csv_if_exists(fname)
        if df_tmp is not None and "date" in df_tmp.columns and not df_tmp.empty:
            all_dates.extend(df_tmp["date"].dropna().tolist())

    if not all_dates:
        print("[ERROR] No dated datasets found to merge.")
        return

    max_date = max(all_dates)
    master = pd.DataFrame({"date": pd.date_range(start=START_DATE, end=max_date).date})

    # 1. Apple Health
    df_health = load_csv_if_exists("apple_health_daily.csv")
    if df_health is not None:
        health_daily = df_health.groupby("date").first().reset_index()
        master = master.merge(health_daily, on="date", how="left")
        print(f"[OK] Apple Health merged ({len(health_daily)} days)")

    # 2. YouTube
    df_yt = load_csv_if_exists("youtube_daily.csv")
    if df_yt is not None:
        yt_daily = df_yt.groupby("date").sum(numeric_only=True).reset_index()
        master = master.merge(yt_daily, on="date", how="left")
        for col in ["youtube_videos_watched", "youtube_late_night_videos"]:
            if col in master.columns:
                master[col] = master[col].fillna(0).astype(int)
        print(f"[OK] YouTube merged ({len(yt_daily)} days)")

    # 3. Calendar
    df_cal = load_csv_if_exists("calendar_events.csv")
    if df_cal is not None:
        cal_daily = df_cal.groupby("date").agg(
            calendar_event_count=("event_title", "count"),
            calendar_total_hours=("duration_hours", "sum"),
        ).reset_index()
        master = master.merge(cal_daily, on="date", how="left")
        master["calendar_event_count"] = master["calendar_event_count"].fillna(0).astype(int)
        master["calendar_total_hours"] = master["calendar_total_hours"].fillna(0.0).round(2)
        print(f"[OK] Calendar merged ({len(cal_daily)} days)")

    # 4. Letterboxd
    df_lb = load_csv_if_exists("letterboxd_watched.csv")
    if df_lb is not None:
        agg_dict = {"movies_watched": ("date", "count")}
        if "Rating" in df_lb.columns:
            agg_dict["avg_movie_rating"] = ("Rating", "mean")
        lb_daily = df_lb.groupby("date").agg(**agg_dict).reset_index()
        master = master.merge(lb_daily, on="date", how="left")
        master["movies_watched"] = master["movies_watched"].fillna(0).astype(int)
        print(f"[OK] Letterboxd merged ({len(lb_daily)} days)")

    # 5. Screen Time -> Wide format (each app as a separate column in hours)
    df_st = load_csv_if_exists("screen_time_all_devices.csv")
    if df_st is not None and "app" in df_st.columns and "minutes" in df_st.columns:
        df_st["app_clean"] = "app_" + df_st["app"].apply(clean_col_name) + "_hours"
        st_pivot = df_st.pivot_table(
            index="date", columns="app_clean", values="minutes", aggfunc="sum", fill_value=0
        ) / 60.0
        st_pivot = st_pivot.round(2)
        st_pivot["total_screen_hours"] = st_pivot.sum(axis=1).round(2)
        master = master.merge(st_pivot.reset_index(), on="date", how="left")
        print(f"[OK] Screen Time pivoted ({st_pivot.shape[1] - 1} apps as separate columns)")

    # 6. Trabzonspor Matches
    df_ts = load_csv_if_exists("trabzonspor_2026_27_all_matches.csv")
    if df_ts is not None and "date" in df_ts.columns:
        keep_ts = [c for c in ["date", "opponent", "result", "points", "score", "goal_diff", "is_europe"] if c in df_ts.columns]
        ts_daily = df_ts[keep_ts].groupby("date").first().reset_index()
        ts_daily = ts_daily.rename(columns={c: f"ts_{c}" for c in ts_daily.columns if c != "date"})
        ts_daily["is_ts_match_day"] = 1
        master = master.merge(ts_daily, on="date", how="left")
        master["is_ts_match_day"] = master["is_ts_match_day"].fillna(0).astype(int)
        print(f"[OK] Trabzonspor matches merged ({len(ts_daily)} match days)")

    # 7. Academic Grades
    df_grades = load_csv_if_exists("academic_grades.csv")
    if df_grades is not None and "date" in df_grades.columns:
        agg_g = {"has_exam": ("date", "count")}
        if "grade_out_of_100" in df_grades.columns:
            agg_g["grade_out_of_100"] = ("grade_out_of_100", "mean")
        if "course_code" in df_grades.columns:
            agg_g["exam_courses"] = ("course_code", lambda x: ", ".join(x.dropna().astype(str)))
        grades_daily = df_grades.groupby("date").agg(**agg_g).reset_index()
        grades_daily["has_exam"] = 1
        master = master.merge(grades_daily, on="date", how="left")
        master["has_exam"] = master["has_exam"].fillna(0).astype(int)
        print(f"[OK] Academic grades merged ({len(grades_daily)} exam/assessment days)")

    # 8. Spotify (Ready for future integration)
    df_sp = load_csv_if_exists("spotify_daily.csv")
    if df_sp is not None and "date" in df_sp.columns:
        sp_daily = df_sp.groupby("date").first().reset_index()
        master = master.merge(sp_daily, on="date", how="left")
        print(f"[OK] Spotify merged ({len(sp_daily)} days)")

    # Save
    master = master.sort_values("date").reset_index(drop=True)
    master.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[DONE] {OUTPUT_PATH} created! 1 row per day: {len(master)} days, {len(master.columns)} columns.")


if __name__ == "__main__":
    merge_all()
