from pathlib import Path
import pandas as pd

INPUT_PATH = Path("data/processed/master_dataset.csv")
OUTPUT_PATH = Path("data/processed/master_dataset_categorized.csv")

# Onaylanan 9 uygulama kategorisi (sadece app_* sütunları)
APP_CATEGORIES = {
    "app_study_prod_hours": [
        "app_apiibkrcom_hours",
        "app_calculator_hours",
        "app_desmoscom_hours",
        "app_eztomheducationcom_hours",
        "app_freenotes_hours",
        "app_ibkr_hours",
        "app_icsearchsabanciunivedu_hours",
        "app_interactivebrokerscouk_hours",
        "app_microsoft_powerpoint_hours",
        "app_microsoft_word_hours",
        "app_preview_hours",
        "app_sabanciunivedu_hours",
        "app_sucoursesabanciunivedu_hours",
        "app_suissabanciunivedu_hours",
    ],
    "app_ai_hours": [
        "app_chatgptcom_hours",
        "app_claudeai_hours",
        "app_gemini_hours",
        "app_geminigooglecom_hours",
    ],
    "app_social_hours": [
        "app_instagram_hours",
        "app_tiktok_hours",
        "app_whatsapp_hours",
        "app_x_hours",
    ],
    "app_entertainment_hours": [
        "app_amazon_prime_video_hours",
        "app_filmmodu2live_hours",
        "app_goodreads_hours",
        "app_hbo_max_hours",
        "app_hbomaxcom_hours",
        "app_letterboxd_hours",
        "app_spotify_hours",
        "app_youtube_hours",
    ],
    "app_sports_hours": [
        "app_canlitribun939top_hours",
        "app_passo_hours",
        "app_pilavyerplaytop_hours",
        "app_taraftarium24tv2com_hours",
        "app_transfermarktcom_hours",
        "app_transfermarktcomtr_hours",
    ],
    "app_erasmus_hours": [
        "app_exchangesabanciunivedu_hours",
        "app_irosabanciunivedu_hours",
        "app_opaspeppiutufi_hours",
        "app_studentpeppiutufi_hours",
        "app_tyyfi_hours",
    ],
    "app_comms_hours": [
        "app_gmail_hours",
        "app_mail_hours",
        "app_mailgooglecom_hours",
        "app_messages_hours",
    ],
    "app_career_hours": [
        "app_pgwd5myworkdayjobscom_hours",
        "app_tusindexcom_hours",
        "app_ulusalstajprogramiiskurgovtr_hours",
    ],
    "app_utility_life_hours": [
        "app_calendar_hours",
        "app_camera_hours",
        "app_clock_hours",
        "app_dagicomtr_hours",
        "app_drive_hours",
        "app_finder_hours",
        "app_gateaoncom_hours",
        "app_goin_hours",
        "app_google_maps_hours",
        "app_googlecom_hours",
        "app_kentkart_hours",
        "app_migros_hours",
        "app_moovit_hours",
        "app_namazvakitleridiyanetgovtr_hours",
        "app_photos_hours",
        "app_quizmytreecom_hours",
        "app_safari_hours",
        "app_skyscannercomtr_hours",
        "app_webflypgscom_hours",
        "app_wikipedia_hours",
    ],
}


def main() -> None:
    df = pd.read_csv(INPUT_PATH)

    # Veri setindeki tüm app_* sütunlarını kontrol et
    all_app_cols = {c for c in df.columns if c.startswith("app_")}
    mapped_cols = {col for cols in APP_CATEGORIES.values() for col in cols}

    unmapped = sorted(all_app_cols - mapped_cols)
    missing_in_df = sorted(mapped_cols - all_app_cols)

    print(f"[CHECK] Toplam app_* sütunu: {len(all_app_cols)}")
    print(f"[CHECK] Kategorize edilen: {len(mapped_cols)}")
    if unmapped:
        print(f"[WARN] Kategorize edilmemiş sütunlar: {unmapped}")
    if missing_in_df:
        print(f"[WARN] CSV'de bulunamayan sütunlar: {missing_in_df}")
    if not unmapped and not missing_in_df:
        print("[OK] Tüm app_* sütunları eksiksiz eşleşti.\n")

    # Ekran süresi verisinin hiç olmadığı günleri tespit et (tüm app_* sütunları NaN)
    all_missing_days = df[sorted(all_app_cols)].isna().all(axis=1).sum()
    print(f"[CHECK] Hiç app_* verisi olmayan (tümü NaN) gün sayısı: {all_missing_days}\n")

    # Her kategori için günlük toplam saat sütunu oluştur
    # En az 1 uygulama verisi varsa topla; tümü NaN ise (veri olmayan gün) NaN bırak
    for cat_name, cols in APP_CATEGORIES.items():
        existing_cols = [c for c in cols if c in df.columns]
        df[cat_name] = df[existing_cols].sum(axis=1, min_count=1).round(4)

    # Kaydet
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"[DONE] Kaydedildi: {OUTPUT_PATH} ({len(df)} satır, {len(df.columns)} sütun)\n")

    # Kontrol için kategori özetleri
    print("Kategori Günlük Ortalama Süreleri (saat):")
    summary = df[list(APP_CATEGORIES.keys())].agg(["count", "mean", "max", "sum"]).T.round(2)
    print(summary.to_string())


if __name__ == "__main__":
    main()
