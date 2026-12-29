cat << 'EOF' > src/10_extract_genis_aile.py
from pathlib import Path
import re
import html as html_lib
import pandas as pd

HTML_PATH = Path("data/raw/Takeout/izleme geçmişi.html")
YT_DAILY_PATH = Path("data/processed/youtube_daily.csv")
MASTER_PATH = Path("data/processed/master_dataset.csv")

TR_MONTHS = {
    "oca": 1, "ocak": 1,
    "şub": 2, "sub": 2, "şubat": 2, "subat": 2,
    "mar": 3, "mart": 3,
    "nis": 4, "nisan": 4,
    "may": 5, "mayıs": 5, "mayis": 5,
    "haz": 6, "haziran": 6,
    "tem": 7, "temmuz": 7,
    "ağu": 8, "agu": 8, "ağustos": 8, "agustos": 8,
    "eyl": 9, "eylül": 9, "eylul": 9,
    "eki": 10, "ekim": 10,
    "kas": 11, "kasım": 11, "kasim": 11,
    "ara": 12, "aralık": 12, "aralik": 12,
}

# Örn: "25 Ara 2026 22:15:30" veya "5 Oca 2025 01:02:03"
DATE_RE = re.compile(
    r"(\d{1,2})\s+([A-Za-zÇĞİÖŞÜçğıöşü]+)\s+(\d{4})\s+(\d{2}):(\d{2}):(\d{2})"
)


def parse_genis_aile_dates(html_path: Path):
    text = html_path.read_text(encoding="utf-8", errors="ignore")
    # Her Takeout kartı 'content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1' içinde yer alır
    blocks = text.split("content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1")
    matched_dates = []

    for blk in blocks[1:]:
        blk_clean = html_lib.unescape(re.sub(r"<[^>]+>", " ", blk))
        blk_low = blk_clean.lower()

        if "geniş aile" not in blk_low and "genis aile" not in blk_low:
            continue

        m = DATE_RE.search(blk_clean)
        if not m:
            continue

        day, mon_str, year, _, _, _ = m.groups()
        mon = TR_MONTHS.get(mon_str.lower().rstrip("."))
        if not mon:
            continue

        matched_dates.append(f"{int(year):04d}-{mon:02d}-{int(day):02d}")

    return matched_dates


def merge_into_csv(csv_path: Path, ga_daily: pd.DataFrame):
    df = pd.read_csv(csv_path)
    for col in ["genis_aile_videos_watched", "watched_genis_aile"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    merged = df.merge(ga_daily, on="date", how="left")
    merged["genis_aile_videos_watched"] = merged["genis_aile_videos_watched"].fillna(0).astype(int)
    merged["watched_genis_aile"] = (merged["genis_aile_videos_watched"] > 0).astype(int)
    merged.to_csv(csv_path, index=False)
    print(f"[DONE] Updated {csv_path} ({len(merged)} rows)")


def main():
    if not HTML_PATH.exists():
        print(f"[ERROR] File not found: {HTML_PATH}")
        return

    dates = parse_genis_aile_dates(HTML_PATH)
    print(f"[INFO] Found {len(dates)} 'Geniş Aile' watch entries in {HTML_PATH.name}")

    if not dates:
        print("[WARN] Hiç kayıt bulunamadı. HTML tarih formatını kontrol edelim.")
        return

    ga_daily = (
        pd.Series(dates, name="date")
        .value_counts()
        .rename_axis("date")
        .reset_index(name="genis_aile_videos_watched")
        .sort_values("date")
    )
    print(f"[INFO] Distinct days with Geniş Aile: {len(ga_daily)}")
    print(ga_daily.tail(10).to_string(index=False))

    if YT_DAILY_PATH.exists():
        merge_into_csv(YT_DAILY_PATH, ga_daily)
    if MASTER_PATH.exists():
        merge_into_csv(MASTER_PATH, ga_daily)


if __name__ == "__main__":
    main()
EOF
python3 src/10_extract_genis_aile.py
