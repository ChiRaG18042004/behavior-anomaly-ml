# Live Synthetic UEBA Demo

This is a presentation-safe simulation of a real-time UEBA system. The model is trained once from the same synthetic pipeline logic as the notebook. After that, every arriving event is scored immediately; the model is not retrained per event.

Open PowerShell in `C:\Users\Asus\Desktop\UEBA`.

Run this once to train the offline model, choose the threshold using validation data, and prepare the local live store:

```powershell
.\venv\Scripts\python.exe .\dashboard\realtime\bootstrap_realtime_ueba.py
```

Open a second PowerShell terminal and start the simulated event stream. It emits one event each second. Leave this terminal running during the demo.

```powershell
.\venv\Scripts\python.exe .\dashboard\realtime\live_event_generator.py --interval 1
```

Open a third PowerShell terminal and start the live dashboard:

```powershell
.\venv\Scripts\python.exe -m streamlit run .\dashboard\realtime\live_ueba_dashboard_app.py
```

Then open the local URL that Streamlit prints, normally `http://localhost:8501`.

For a quick test that stops automatically, use:

```powershell
.\venv\Scripts\python.exe .\dashboard\realtime\live_event_generator.py --count 10 --interval 0
```

## Viva explanation

`bootstrap_realtime_ueba.py` is the offline preparation stage. It trains Isolation Forest on normal training data, fits a second detector (LocalOutlierFactor) on the same data, applies the hybrid scoring formula to validation data, and saves the threshold and both trained model artifacts.

`live_event_generator.py` represents a source system sending events. For each event it builds the five UEBA features from that user's saved history, scores the event, compares the hybrid score with the validation threshold, gets a second opinion from LOF, and stores the result in SQLite.

`live_ueba_dashboard_app.py` reads the latest scored rows from SQLite every two seconds. The dashboard shows the predicted result, risk score, risk band, and strongest signal. The synthetic ground-truth label is deliberately hidden because a real analyst would not know it at the instant an event arrives.

## Two-detector ensemble (Isolation Forest + LOF)

`predicted_anomaly` is now the AND of two independent votes, stored per event as `if_flag` and `lof_flag`:

- `if_flag`: the existing hybrid score (Isolation Forest model signal blended with rule-based signals) crosses the validation-chosen threshold. This measures *global* rarity.
- `lof_flag`: LocalOutlierFactor, fit on the same five features, flags the event as a *local* density outlier relative to its nearest neighbors.

An event is only counted as `predicted_anomaly` when both agree. `hybrid_score`, `risk_score`, and `risk_band` are computed exactly as before, so they stay comparable to the pre-ensemble numbers; only the final alert decision changed.

After collecting live events, run:

```powershell
.\venv\Scripts\python.exe .\dashboard\realtime\evaluate_live_ensemble.py
```

This prints precision/recall for the IF-only decision versus the ensemble decision on the real live data, alongside the recorded single-detector baseline (precision 0.372, recall 0.889), and saves the full breakdown to `ensemble_evaluation_result.json`. It also reports how many of IF's alerts LOF overruled, split into how many were actually false positives (correctly filtered) versus true positives (missed as a cost of the stricter rule) — the number to lead with for the mentor is that ratio.