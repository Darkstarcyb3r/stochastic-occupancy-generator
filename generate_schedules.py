import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import csv
import logging
import time
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_yearly_schedules(cfg):
    dates = pd.date_range(start=cfg["start_date"], periods=8760, freq="h")
    dow = dates.dayofweek.values
    hod = dates.hour.values

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(exist_ok=True)

    logging.info(f"🚀 Generating {cfg['n_realizations']} realizations × {len(cfg['spaces'])} spaces...")
    start_time = time.time()

    for space_id, space_cfg in cfg["spaces"].items():
        ashrae_key = space_cfg["ashrae_key"]
        max_cap = space_cfg["max_capacity"]
        noise_std = space_cfg.get("noise_std", 0.2)

        weekday_profile = np.array(cfg["profiles"][ashrae_key]["weekday"])
        weekend_profile = np.array(cfg["profiles"].get(ashrae_key, {}).get("weekend", weekday_profile))

        base_fractions = np.where(dow < 5, weekday_profile[hod], weekend_profile[hod])

        noise_matrix = np.random.normal(1.0, noise_std, size=(8760, cfg["n_realizations"]))
        raw_occ = base_fractions[:, None] * noise_matrix * max_cap
        bounded_occ = np.minimum(raw_occ, max_cap)
        yearly_data = bounded_occ / max_cap

        filename = f"{space_id}_yearly.csv"
        filepath = output_dir / filename

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["hour_index", "day_of_week", "hour_of_day", "occupancy_fraction", "realization_id"])
            for real in range(cfg["n_realizations"]):
                col_data = yearly_data[:, real]
                for h_idx in range(8760):
                    writer.writerow([h_idx, dow[h_idx], hod[h_idx], round(col_data[h_idx], 4), real])

        logging.info(f"✅ Saved: {filepath} ({8760 * cfg['n_realizations']:,} rows)")

    elapsed = time.time() - start_time
    logging.info(f"🎉 Complete in {elapsed:.1f}s. Output: {output_dir.absolute()}")

if __name__ == "__main__":
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("config.yaml")
    if not config_path.exists():
        logging.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    cfg = load_config(config_path)
    generate_yearly_schedules(cfg)

