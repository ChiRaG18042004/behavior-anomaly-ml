# UEBA Dashboard

## Files

- `build_ueba_dashboard_data.py`: rebuilds the final scored test-set CSV from the CERT raw files
- `ueba_dashboard_app.py`: Streamlit dashboard
- `ueba_dashboard_data.csv`: generated scored dataset for the dashboard
- `ueba_dashboard_summary.json`: generated metrics summary
- `ueba_feature_importance.csv`: generated feature importance table

## Build the Dashboard Data

Run this from PowerShell:

```powershell
cd C:\Users\Asus\Documents\Codex\2026-07-09\s
python outputs\build_ueba_dashboard_data.py
```

This will read:

- `C:\Users\Asus\Desktop\UEBA\data\cert_r4_2\r4.2\logon.csv`
- `C:\Users\Asus\Desktop\UEBA\data\cert_r4_2\r4.2\device.csv`
- `C:\Users\Asus\Desktop\UEBA\data\cert_r4_2\answers\`

## Run the Dashboard

```powershell
cd C:\Users\Asus\Documents\Codex\2026-07-09\s
python -m streamlit run outputs\ueba_dashboard_app.py
```

## What the Dashboard Shows

- test-set size
- predicted alerts
- unique alerted users
- top alerts table
- top risky users
- alerts over time
- risk score distribution
- per-user drill-down timeline
- feature importance

## Mentor-Friendly Description

This dashboard is the analyst-facing layer built on top of the enriched logon-only RandomForest model. It combines login behavior with device context plus session-level HTTP and file signals, then shows which users and PCs are most suspicious, which alerts are highest risk, and what behavior signals caused those alerts to stand out.
