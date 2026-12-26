import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime
import re
import json
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================
START_DATE = pd.to_datetime("2026-09-28").date()
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. APPLE HEALTH CLEANING
# ==========================================
def clean_apple_health():
    zip_path = RAW_DIR / "apple health.zip"
    if not zip_path.exists():
        print(f"[SKIP] {zip_path} bulunamadı.")
        return

    print("Apple Health verisi işleniyor...")
    records = []

    with zipfile.ZipFile(zip_path, "r") as z:
        xml_candidates = [name for name in z.namelist() if name.endswith("export.xml")]
        if not xml_candidates:
            print("[ERROR] Zip içinde export.xml bulunamadı.")
            return

        with z.open(xml_candidates[0]) as f:
            tree = ET.parse(f)
            root = tree.getroot()

            target_types = {
                "HKQuantityTypeIdentifierStepCount": "steps",
                "HKQuantityTypeIdentifierDistanceWalkingRunning": "distance_km",
                "HKQuantityTypeIdentifierActiveEnergyBurned": "active_calories",
                "HKQuantityTypeIdentifierHeartRate": "heart_rate",
                "HKCategoryTypeIdentifierSleepAnalysis": "sleep_hours",
            }

            for rec in root.findall("Record"):
                rec_type = rec.attrib.get("type")
                if rec_type not in target_types:
                    continue

                start_str = rec.attrib.get("startDate", "")
                if not start_str:
                    continue

                rec_date = pd.to_datetime(start_str[:10]).date()
                if rec_date < START_DATE:
                    continue

                metric = target_types[rec_type]
                if metric == "sleep_hours":
                    end_str = rec.attrib.get("endDate", "")
                    if not end_str:
                        continue
                    t1 = pd.to_datetime(start_str)
                    t2 = pd.to_datetime(end_str)
                    val = (t2 - t1).total_seconds() / 3600.0
                    sleep_val = rec.attrib.get("value", "")
                    if "InBed" in sleep_val:
                        continue
                else:
                    try:
                        val = float(rec.attrib.get("value", 0))
                    except ValueError:
                        continue

                records.append({"date": rec_date, "metric": metric, "value": val})

    if not records:
        print(f"[WARN] {START_DATE} ve sonrası için Apple Health kaydı bulunamadı.")
        return

    df = pd.DataFrame(records)

    daily_steps = df[df["metric"] == "steps"].groupby("date")["value"].sum()
    daily_dist = df[df["metric"] == "distance_km"].groupby("date")["value"].sum()
    daily_cal = df[df["metric"] == "active_calories"].groupby("date")["value"].sum()
    daily_hr = df[df["metric"] == "heart_rate"].groupby("date")["value"].mean()
    daily_sleep = df[df["metric"] == "sleep_hours"].groupby("date")["value"].sum()

    summary = pd.DataFrame({
        "steps": daily_steps,
        "distance_km": daily_dist.round(2),
        "active_calories": daily_cal.round(1),
        "avg_heart_rate": daily_hr.round(1),
        "sleep_hours": daily_sleep.round(2),
    }).reset_index().sort_values("date")

    out_path = PROCESSED_DIR / "apple_health_daily.csv"
    summary.to_csv(out_path, index=False)
    print(f"[OK] {out_path} kaydedildi. ({len(summary)} gün)")


# ==========================================
# 2. CALENDAR (.ics) CLEANING
# ==========================================
def clean_calendar():
    ics_path = RAW_DIR / "takvim.ics"
    if not ics_path.exists():
        print(f"[SKIP] {ics_path} bulunamadı.")
        return

    print("Takvim (.ics) verisi işleniyor...")
    content = ics_path.read_text(encoding="utf-8", errors="ignore")
    events_raw = content.split("BEGIN:VEVENT")[1:]

    rows = []
    for block in events_raw:
        summary_match = re.search(r"SUMMARY:(.*)", block)
        dtstart_match = re.search(r"DTSTART[^:]*:(\d{8}(?:T\d{6}Z?)?)", block)
        dtend_match = re.search(r"DTEND[^:]*:(\d{8}(?:T\d{6}Z?)?)", block)

        if not dtstart_match:
            continue

        start_raw = dtstart_match.group(1)
        event_date = pd.to_datetime(start_raw[:8], format="%Y%m%d").date()
        if event_date < START_DATE:
            continue

        title = summary_match.group(1).strip() if summary_match else "Untitled"

        duration_hours = None
        if dtend_match and "T" in start_raw and "T" in dtend_match.group(1):
            t1 = datetime.strptime(start_raw[:15], "%Y%m%dT%H%M%S")
            t2 = datetime.strptime(dtend_match.group(1)[:15], "%Y%m%dT%H%M%S")
            duration_hours = round((t2 - t1).total_seconds() / 3600.0, 2)

        rows.append({
            "date": event_date,
            "event_title": title,
            "duration_hours": duration_hours,
        })

    if not rows:
        print(f"[WARN] {START_DATE} ve sonrası için takvim etkinliği bulunamadı.")
        return

    df_cal = pd.DataFrame(rows).sort_values("date")
    out_path = PROCESSED_DIR / "calendar_events.csv"
    df_cal.to_csv(out_path, index=False)
    print(f"[OK] {out_path} kaydedildi. ({len(df_cal)} etkinlik)")


# ==========================================
# 3. LETTERBOXD CLEANING
# ==========================================
def clean_letterboxd():
    lb_dir = RAW_DIR / "letterboxd-nildrkli-2026-12-24-18-53-utc"
    if not lb_dir.exists():
        print(f"[SKIP] {lb_dir} bulunamadı.")
        return

    print("Letterboxd verisi işleniyor...")
    diary_path = lb_dir / "diary.csv"
    watched_path = lb_dir / "watched.csv"

    source_path = diary_path if diary_path.exists() else watched_path
    if not source_path.exists():
        print("[ERROR] Letterboxd klasöründe diary.csv veya watched.csv bulunamadı.")
        return

    df = pd.read_csv(source_path)

    date_col = "Watched Date" if "Watched Date" in df.columns else "Date"
    df["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df[df["date"] >= START_DATE].sort_values("date")

    keep_cols = [c for c in ["date", "Name", "Year", "Rating", "Rewatch"] if c in df.columns]
    df_clean = df[keep_cols]

    out_path = PROCESSED_DIR / "letterboxd_watched.csv"
    df_clean.to_csv(out_path, index=False)
    print(f"[OK] {out_path} kaydedildi. ({len(df_clean)} film)")


# ==========================================
# 4. YOUTUBE CLEANING (Türkçe Takeout HTML/JSON)
# ==========================================
def clean_youtube():
    takeout_dir = RAW_DIR / "Takeout"
    if not takeout_dir.exists():
        print(f"[SKIP] {takeout_dir} bulunamadı.")
        return

    print("YouTube verisi işleniyor...")
    records = []

    tr_months = {
        "Oca": "01", "Şub": "02", "Mar": "03", "Nis": "04",
        "May": "05", "Haz": "06", "Tem": "07", "Ağu": "08",
        "Eyl": "09", "Eki": "10", "Kas": "11", "Ara": "12",
    }

    html_files = list(takeout_dir.rglob("izleme-geçmişi.html")) + list(takeout_dir.rglob("watch-history.html"))
    json_files = list(takeout_dir.rglob("izleme-geçmişi.json")) + list(takeout_dir.rglob("watch-history.json"))

    if html_files:
        content = html_files[0].read_text(encoding="utf-8", errors="ignore")
        # Türkçe tarih kalıbı: örn. 28 Eyl 2026 22:15:30
        tr_matches = re.findall(
            r"(\d{1,2})\s+(Oca|Şub|Mar|Nis|May|Haz|Tem|Ağu|Eyl|Eki|Kas|Ara)\s+(\d{4})\s+(\d{2}):(\d{2}):(\d{2})",
            content
        )
        for day, mon_tr, year, hour, minute, second in tr_matches:
            mon_num = tr_months[mon_tr]
            dt = datetime.strptime(f"{year}-{mon_num}-{int(day):02d} {hour}:{minute}:{second}", "%Y-%m-%d %H:%M:%S")
            rec_date = dt.date()
            if rec_date < START_DATE:
                continue
            records.append({"date": rec_date, "hour": dt.hour})

        # Yedek: İngilizce tarih kalıbı varsa onu da dene
        if not records:
            en_matches = re.findall(
                r"([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4},\s+\d{1,2}:\d{2}:\d{2}\s+(?:AM|PM))",
                content
            )
            for d_str in en_matches:
                dt = pd.to_datetime(d_str, errors="coerce")
                if pd.isna(dt):
                    continue
                rec_date = dt.date()
                if rec_date < START_DATE:
                    continue
                records.append({"date": rec_date, "hour": dt.hour})

    elif json_files:
        with open(json_files[0], "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                time_str = item.get("time", "")
                if not time_str:
                    continue
                dt = pd.to_datetime(time_str, errors="coerce")
                if pd.isna(dt):
                    continue
                rec_date = dt.date()
                if rec_date < START_DATE:
                    continue
                records.append({"date": rec_date, "hour": dt.hour})
    else:
        print("[ERROR] Takeout içinde izleme-geçmişi.html veya .json bulunamadı.")
        return

    if not records:
        print(f"[WARN] {START_DATE} ve sonrası için YouTube izleme kaydı bulunamadı.")
        return

    df = pd.DataFrame(records)
    df["is_late_night"] = df["hour"].between(0, 5).astype(int)
    daily = df.groupby("date").agg(
        youtube_videos_watched=("date", "count"),
        youtube_late_night_videos=("is_late_night", "sum"),
    ).reset_index().sort_values("date")

    out_path = PROCESSED_DIR / "youtube_daily.csv"
    daily.to_csv(out_path, index=False)
    print(f"[OK] {out_path} kaydedildi. ({len(daily)} gün, toplam {len(df)} video)")


# ==========================================
# RUN ALL
# ==========================================
if __name__ == "__main__":
    print(f"--- Veri Temizleme Başladı (Başlangıç Tarihi: {START_DATE}) ---")
    clean_apple_health()
    clean_calendar()
    clean_letterboxd()
    clean_youtube()
    print("--- Tüm işlemler tamamlandı ---")
