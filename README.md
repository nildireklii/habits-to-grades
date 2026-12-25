# Habits to Grades 📊⚽

This project analyzes how daily habits (screen time, physical activity/sleep from Apple Health) and **Trabzonspor match outcomes** correlate with academic performance during the **2026 Fall Semester** (DSA 210 Term Project).

## 🎯 Hypotheses
1. **Match Day Effect:** Trabzonspor match outcomes (especially losses/draws) affect the next day's social media usage (`X`), sleep duration, and study time.
2. **Habits & Grades:** Sleep duration, daily step count, and `Study_Productivity` / `AI` screen time in the days leading up to exams correlate with exam scores.

## 📁 Repository Structure
```text
habits-to-grades/
├── data/
│   ├── raw/                  # Raw datasets (apple health.zip, etc.)
│   └── processed/            # Cleaned CSVs ready for analysis (screen_time_all_devices.csv)
├── notebooks/                # EDA and hypothesis testing notebooks (.ipynb)
├── src/                      # Data cleaning and merging scripts (.py)
├── reports/
│   └── figures/              # Generated plots and visualizations
├── .gitignore
├── requirements.txt
└── README.md
