"""Public Real Tactile Dataset Adapter for dexrob/BioTac_slide_20_50.

Loads real physical BioTac electrode/pressure (_bio.csv), Cartesian pose (_cp.csv),
and Cartesian wrench (_cw.csv) logs, aligns them by nearest timestamp, and maps
normal contact force and displacement/tactile channels to AP-v3.0 observations.

Field Audit (explicitly declaring present vs missing fields):
- Present: timestamp, fz (normal force), posz (Cartesian z), pdc (fluid pressure),
  ele1..ele19 (19 electrode impedances).
- Missing from raw CSVs: ground-truth Young's modulus [Pa], explicit hardware
  saturation threshold S, and uncollected closed-loop actions (offline replay only).
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AlignedTactileTrajectory:
    material_id: str
    timestamps: np.ndarray
    normal_force: np.ndarray
    normal_disp: np.ndarray
    pdc_signal: np.ndarray
    ele_mean_signal: np.ndarray
    secant_stiffness_est: float


def load_biotac_slide_material(data_dir: Path, material_id: str) -> AlignedTactileTrajectory:
    """Load and timestamp-align _bio, _cp, _cw CSVs for a material trial."""
    bio_path = data_dir / f"{material_id}_10_bio.csv"
    cp_path = data_dir / f"{material_id}_10_cp.csv"
    cw_path = data_dir / f"{material_id}_10_cw.csv"

    def _read_csv(p: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        with p.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = [h.strip() for h in next(reader) if h.strip()]
            cols: dict[str, list[float]] = {h: [] for h in header}
            for row in reader:
                if not row:
                    continue
                for i, h in enumerate(header):
                    if i < len(row) and row[i].strip():
                        cols[h].append(float(row[i]))
        arrs = {h: np.array(v, dtype=np.float64) for h, v in cols.items()}
        return arrs["timestamp"], arrs

    t_bio, bio = _read_csv(bio_path)
    t_cp, cp = _read_csv(cp_path)
    t_cw, cw = _read_csv(cw_path)

    # Align cp and cw onto bio timestamps
    idx_cp = np.clip(np.searchsorted(t_cp, t_bio), 0, len(t_cp) - 1)
    idx_cw = np.clip(np.searchsorted(t_cw, t_bio), 0, len(t_cw) - 1)

    fz_raw = cw["fz"][idx_cw]
    pz_raw = cp["posz"][idx_cp]
    pdc_raw = bio["pdc"]
    ele_cols = [bio[f"ele{k}"] for k in range(1, 20) if f"ele{k}" in bio]
    ele_mean = np.mean(np.stack(ele_cols, axis=1), axis=1)

    # Baseline-subtract initial pre-contact window (first 20 samples)
    fz0 = float(np.mean(fz_raw[:20]))
    pz0 = float(np.mean(pz_raw[:20]))
    pdc0 = float(np.mean(pdc_raw[:20]))
    ele0 = float(np.mean(ele_mean[:20]))

    force_n = np.maximum(np.abs(fz_raw - fz0), 0.0)
    disp_m = np.maximum(np.abs(pz_raw - pz0), 0.0)
    pdc_sig = np.maximum(np.abs(pdc_raw - pdc0), 0.0)
    ele_sig = np.maximum(np.abs(ele_mean - ele0), 0.0)

    # Estimate secant stiffness over active contact samples (force > 20% peak)
    f_peak = float(np.max(force_n))
    active = force_n > max(0.2 * f_peak, 0.05)
    if np.any(active) and np.mean(disp_m[active]) > 1e-6:
        k_est = float(np.median(force_n[active] / np.maximum(disp_m[active], 1e-5)))
    else:
        k_est = 1.0

    return AlignedTactileTrajectory(
        material_id=material_id,
        timestamps=t_bio - t_bio[0],
        normal_force=force_n,
        normal_disp=disp_m,
        pdc_signal=pdc_sig,
        ele_mean_signal=ele_sig,
        secant_stiffness_est=k_est,
    )


def audit_metadata(data_dir: Path) -> list[dict[str, object]]:
    meta_path = data_dir / "METADATA.json"
    if not meta_path.exists():
        return []
    return json.loads(meta_path.read_text(encoding="utf-8"))
