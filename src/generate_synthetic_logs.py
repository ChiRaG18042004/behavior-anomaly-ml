from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_logs(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    departments = rng.choice(["engineering", "finance", "sales", "ops", "hr"], rows)
    login_hour = np.clip(rng.normal(11, 4, rows).round(), 0, 23).astype(int)
    failed_logins = rng.poisson(0.7, rows)
    data_download_mb = rng.gamma(shape=2.2, scale=35, size=rows).round(2)
    files_touched = rng.poisson(18, rows)
    external_emails = rng.poisson(3, rows)
    new_device = rng.binomial(1, 0.08, rows)
    privilege_action = rng.binomial(1, 0.06, rows)
    travel_velocity_km = rng.gamma(shape=1.3, scale=90, size=rows).round(2)

    night_login = ((login_hour <= 5) | (login_hour >= 22)).astype(int)
    risk_score = (
        0.14 * failed_logins
        + 0.006 * data_download_mb
        + 0.018 * files_touched
        + 0.055 * external_emails
        + 0.90 * new_device
        + 1.15 * privilege_action
        + 0.004 * travel_velocity_km
        + 0.75 * night_login
        + rng.normal(0, 0.25, rows)
    )
    threshold = np.quantile(risk_score, 0.88)
    is_anomaly = (risk_score > threshold).astype(int)

    return pd.DataFrame(
        {
            "department": departments,
            "login_hour": login_hour,
            "failed_logins": failed_logins,
            "data_download_mb": data_download_mb,
            "files_touched": files_touched,
            "external_emails": external_emails,
            "new_device": new_device,
            "privilege_action": privilege_action,
            "travel_velocity_km": travel_velocity_km,
            "is_anomaly": is_anomaly,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=2500)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_behavior_logs.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    make_logs(args.rows, args.seed).to_csv(args.out, index=False)
    print(f"Wrote {args.rows} rows to {args.out}")


if __name__ == "__main__":
    main()
