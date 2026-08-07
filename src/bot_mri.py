"""
bot_mri.py
Automatiza el pipeline completo de análisis geométrico del fémur
para los tres perfiles de dispositivo (smartphone, tablet, laptop).

Para cada perfil:
  1. Redimensiona los cortes al tamaño del perfil
  2. Detecta fronteras del fémur en cortes axiales
  3. Detecta el eje del fémur en cortes sagitales y coronales
  4. Guarda resultados en outputs/femur/<dispositivo>/

Uso:
    python -m src.bot_mri                    # procesa los 3 perfiles
    python -m src.bot_mri --device laptop    # procesa solo un perfil
"""

import logging
import csv
import argparse
import cv2
import numpy as np
import nibabel as nib
from pathlib import Path
from sklearn.decomposition import PCA

from optimizer import get_all_profiles, get_profile, DeviceProfile

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
FEMUR_DIR  = DATA_DIR / "femur"
OUTPUT_DIR = BASE_DIR / "outputs" / "femur"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ── Utilidades ────────────────────────────────────────────────────────────────

def normalize(slice_2d: np.ndarray) -> np.ndarray:
    """Normaliza un corte 2D al rango 0-255."""
    slice_2d = slice_2d.astype(np.float32)
    min_val, max_val = slice_2d.min(), slice_2d.max()
    if max_val - min_val == 0:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    return ((slice_2d - min_val) / (max_val - min_val) * 255).astype(np.uint8)


def resize_slice(slice_2d: np.ndarray, profile: DeviceProfile) -> np.ndarray:
    """Redimensiona un corte al tamaño del perfil del dispositivo."""
    return cv2.resize(slice_2d, profile.resolution, interpolation=cv2.INTER_AREA)


def get_central_slice(mask_vol: np.ndarray, axis: int) -> tuple:
    """Encuentra el corte con mayor presencia de fémur en el eje dado."""
    sums = [mask_vol[i, :, :].sum() if axis == 0
            else mask_vol[:, i, :].sum()
            for i in range(mask_vol.shape[axis])]
    idx = int(np.argmax(sums))
    if axis == 0:
        return idx, mask_vol[idx, :, :]
    return idx, mask_vol[:, idx, :]


# ── Detección de fronteras (axial) ────────────────────────────────────────────

def detect_borders(mri_slice: np.ndarray, mask_slice: np.ndarray,
                   profile: DeviceProfile) -> dict:
    """Detecta fronteras del fémur en un corte axial redimensionado al perfil."""
    mri_r  = resize_slice(normalize(mri_slice), profile)
    mask_r = resize_slice((mask_slice > 0).astype(np.uint8) * 255, profile)

    contours, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= profile.min_contour_area]

    if not contours:
        return {"status": "sin_contorno"}

    main = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(main)
    peri = cv2.arcLength(main, closed=True)
    circ = round((4 * np.pi * area) / (peri ** 2), 4) if peri > 0 else 0.0

    M  = cv2.moments(main)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
    x, y, w, h = cv2.boundingRect(main)

    # Dibujar sobre imagen redimensionada
    img_color = cv2.cvtColor(mri_r, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(img_color, [main], -1, (0, 255, 0), 1)
    cv2.circle(img_color, (cx, cy), 2, (0, 0, 255), -1)
    cv2.rectangle(img_color, (x, y), (x + w, y + h), (255, 0, 0), 1)

    return {
        "status":       "ok",
        "resolution":   f"{profile.resolution[0]}x{profile.resolution[1]}",
        "area_px":      round(area, 2),
        "perimeter_px": round(peri, 2),
        "circularity":  circ,
        "centroid_x":   cx,
        "centroid_y":   cy,
        "bbox_w":       w,
        "bbox_h":       h,
        "img":          img_color,
    }


# ── Detección de eje (sagital y coronal) ──────────────────────────────────────

def detect_axis(mri_slice: np.ndarray, mask_slice: np.ndarray,
                profile: DeviceProfile) -> dict:
    """Detecta el eje del fémur en un corte sagital o coronal con PCA."""
    mri_r  = resize_slice(normalize(mri_slice), profile)
    mask_r = resize_slice((mask_slice > 0).astype(np.uint8), profile)

    points = np.column_stack(np.where(mask_r > 0))
    if len(points) < 10:
        return {"status": "pocos_puntos"}

    pca = PCA(n_components=2)
    pca.fit(points)

    centroid  = pca.mean_
    cx, cy    = int(centroid[0]), int(centroid[1])
    direction = pca.components_[0]
    angle     = np.degrees(np.arctan2(direction[0], direction[1]))
    length    = int(np.sqrt(pca.explained_variance_[0]) * 2)

    x1 = int(cx - direction[0] * length)
    y1 = int(cy - direction[1] * length)
    x2 = int(cx + direction[0] * length)
    y2 = int(cy + direction[1] * length)

    # Dibujar eje sobre imagen redimensionada
    img_color = cv2.cvtColor(mri_r, cv2.COLOR_GRAY2BGR)
    cv2.line(img_color, (y1, x1), (y2, x2), (0, 255, 255), 1)
    cv2.circle(img_color, (cy, cx), 3, (0, 0, 255), -1)
    cv2.putText(img_color, f"{round(angle, 1)}deg",
                (cy + 3, cx - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                (0, 255, 255), 1)

    return {
        "status":      "ok",
        "resolution":  f"{profile.resolution[0]}x{profile.resolution[1]}",
        "angle_deg":   round(angle, 2),
        "centroid_x":  cx,
        "centroid_y":  cy,
        "n_points":    len(points),
        "img":         img_color,
    }


# ── Pipeline por perfil ───────────────────────────────────────────────────────

def run_profile(profile: DeviceProfile, femur_dir: Path, output_dir: Path) -> None:
    """Ejecuta el análisis geométrico completo para un perfil de dispositivo."""

    log.info("=" * 55)
    log.info("Perfil: %s (%dx%d px)",
             profile.name.upper(), *profile.resolution)
    log.info("=" * 55)

    cases = sorted([d for d in femur_dir.iterdir() if d.is_dir()])
    if not cases:
        log.warning("No se encontraron casos en %s", femur_dir)
        return

    # Carpetas de salida del perfil
    profile_dir  = output_dir / profile.name
    borders_dir  = profile_dir / "borders"
    axis_dir     = profile_dir / "axis"
    borders_csv  = profile_dir / "borders_results.csv"
    axis_csv     = profile_dir / "axis_results.csv"

    for d in [borders_dir, axis_dir]:
        d.mkdir(parents=True, exist_ok=True)

    border_fields = [
        "case", "side", "slice_idx", "status", "resolution",
        "area_px", "perimeter_px", "circularity",
        "centroid_x", "centroid_y", "bbox_w", "bbox_h",
    ]
    axis_fields = [
        "case", "side", "plane", "slice_idx", "status", "resolution",
        "angle_deg", "centroid_x", "centroid_y", "n_points",
    ]

    with open(borders_csv, "w", newline="") as bf, \
         open(axis_csv,   "w", newline="") as af:

        b_writer = csv.DictWriter(bf, fieldnames=border_fields)
        a_writer = csv.DictWriter(af, fieldnames=axis_fields)
        b_writer.writeheader()
        a_writer.writeheader()

        for i, case_dir in enumerate(cases, start=1):
            mri_path = case_dir / "mri.nii.gz"
            seg_dir  = case_dir / "segmentations"

            if not mri_path.exists():
                continue

            mri_vol = nib.load(str(mri_path)).get_fdata()
            case_out_b = borders_dir / case_dir.name
            case_out_a = axis_dir / case_dir.name
            case_out_b.mkdir(exist_ok=True)
            case_out_a.mkdir(exist_ok=True)

            for side in ["left", "right"]:
                mask_path = seg_dir / f"femur_{side}.nii.gz"
                if not mask_path.exists():
                    continue

                mask_vol = nib.load(str(mask_path)).get_fdata()

                # ── Fronteras en axial ──────────────────────────────────────
                z_slices = [z for z in range(mask_vol.shape[2])
                            if mask_vol[:, :, z].sum() > 0]
                if z_slices:
                    z = z_slices[len(z_slices) // 2]
                    result = detect_borders(
                        mri_vol[:, :, z], mask_vol[:, :, z], profile)
                    result.update({"case": case_dir.name, "side": side,
                                   "slice_idx": z})
                    img = result.pop("img", None)
                    for f in border_fields:
                        result.setdefault(f, "-")
                    b_writer.writerow({k: result[k] for k in border_fields})
                    if img is not None and result["status"] == "ok":
                        cv2.imwrite(
                            str(case_out_b / f"{side}_axial_z{z}.png"), img)

                # ── Eje en sagital y coronal ────────────────────────────────
                for plane, ax_idx in [("sagital", 0), ("coronal", 1)]:
                    idx, mask_sl = get_central_slice(mask_vol, ax_idx)
                    mri_sl = (mri_vol[idx, :, :] if ax_idx == 0
                              else mri_vol[:, idx, :])
                    result = detect_axis(mri_sl, mask_sl, profile)
                    result.update({"case": case_dir.name, "side": side,
                                   "plane": plane, "slice_idx": idx})
                    img = result.pop("img", None)
                    for f in axis_fields:
                        result.setdefault(f, "-")
                    a_writer.writerow({k: result[k] for k in axis_fields})
                    if img is not None and result["status"] == "ok":
                        cv2.imwrite(
                            str(case_out_a / f"{side}_{plane}_z{idx}.png"), img)

            if i % 5 == 0:
                log.info("  Procesados %d / %d casos...", i, len(cases))

        log.info("Perfil %s completo.", profile.name.upper())
        log.info("  ✓ Borders CSV: %s", borders_csv)
        log.info("  ✓ Axis CSV   : %s", axis_csv)


def run_bot(device: str = None) -> None:
    """Punto de entrada. Si device=None procesa los 3 perfiles."""
    profiles = {device: get_profile(device)} if device else get_all_profiles()
    log.info("Bot MRI iniciado. Perfiles: %s", list(profiles.keys()))
    for profile in profiles.values():
        run_profile(profile, FEMUR_DIR, OUTPUT_DIR)
    log.info("Bot MRI finalizado. Resultados en: %s", OUTPUT_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bot MRI — análisis geométrico del fémur")
    parser.add_argument(
        "--device",
        choices=["smartphone", "tablet", "laptop"],
        default=None,
        help="Perfil de dispositivo. Si no se especifica, procesa los 3.",
    )
    args = parser.parse_args()
    run_bot(device=args.device)