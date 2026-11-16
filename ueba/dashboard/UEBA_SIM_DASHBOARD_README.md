# Synthetic UEBA Dashboard

This dashboard is for the current synthetic `ueba_pipeline.ipynb` notebook, not the older CERT dataset pipeline.

## Files

- `build_ueba_sim_dashboard_data.py`: rebuilds the scored test-set data from the synthetic UEBA notebook logic
- `ueba_sim_dashboard_app.py`: Streamlit dashboard for the synthetic UEBA model
- `ueba_sim_dashboard_data.csv`: generated dashboard dataset
- `ueba_sim_dashboard_summary.json`: generated metrics summary

## Build the Dashboard Data

Run this from PowerShell:

```powershell
cd C:\Users\Asus\Desktop\UEBA
venv\Scripts\python.exe dashboard\build_ueba_sim_dashboard_data.py
```

## Run the Dashboard In VS Code

```powershell
cd C:\Users\Asus\Desktop\UEBA
venv\Scripts\python.exe -m streamlit run dashboard\ueba_sim_dashboard_app.py
```

Then open the local Streamlit URL shown in the terminal.

## What the Dashboard Shows

- notebook-aligned test metrics
- top alerts ranked by hybrid risk score
- risky users summary
- predicted alerts over time
- anomaly/event-type mix
- average contribution of each hybrid score component
- risk band distribution
- per-user event timeline

## Mentor-Friendly Description

This dashboard is the analyst-facing layer for the synthetic UEBA notebook. It starts from simulated user behavior, scores each event with Isolation Forest plus behavioral risk signals, and then presents the highest-risk events, the most suspicious users, and the exact signals that pushed each alert upward.
