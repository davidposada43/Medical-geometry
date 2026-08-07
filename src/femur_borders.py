"""
femur_borders.py
Detecta las fronteras (contornos) del fémur en cortes axiales,
usando las máscaras de segmentación del dataset TotalSegmentator MRI.

Para cada caso:
  - Lee la máscara femur_left.nii.gz y femur_right.nii.gz
  - Recorre cada corte axial donde hay fémur presente
  - Detecta el contorno del hueso con OpenCV
  - Guarda imágenes con contornos dibujados en outputs/femur/borders/axial/
  - Guarda métricas geométricas en outputs/femur/borders/axial_results.csv
"""

import logging
import csv
import cv2
import numpy as np
import nibabel as nib
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
FEMUR_DIR   = DATA_DIR / "femur"
BORDERS_DIR = BASE_DIR / "outputs" / "femur" / "borders" / "axial"
RESULTS_CSV = BASE_DIR / "outputs" / "femur" / "borders" / "axial_results.csv"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def normalize(slice_2d: np.ndarray) -> np.ndarray:
    """Normaliza un corte 2D al rango 0-255."""
    slice_2d = slice_2d.astype(np.float32)
    min_val, max_val = slice_2d.min(), slice_2d.max()
    if max_val - min_val == 0:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    return ((slice_2d - min_val) / (max_val - min_val) * 255).astype(np.uint8)


def extract_border_features(mask_slice: np.ndarray) -> dict:
    """
    Detecta el contorno del fémur en un corte axial de la máscara
    y extrae métricas geométricas.

    La máscara es binaria: 1 donde hay fémur, 0 donde no hay.
    """
    # Convertir máscara a imagen binaria 0/255
    binary = (mask_slice > 0).astype(np.uint8) * 255

    # Detectar contornos
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {"status": "sin_contorno"}

    main_contour = max(contours, key=cv2.contourArea)
    area         = cv2.contourArea(main_contour)

    if area < 10:
        return {"status": "area_minima"}

    perimeter = cv2.arcLength(main_contour, closed=True)

    circularity = 0.0
    if perimeter > 0:
        circularity = round((4 * np.pi * area) / (perimeter ** 2), 4)

    M  = cv2.moments(main_contour)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0

    x, y, w, h = cv2.boundingRect(main_contour)

    return {
        "status":        "ok",
        "n_contours":    len(contours),
        "area_px":       round(area, 2),
        "perimeter_px":  round(perimeter, 2),
        "circularity":   circularity,
        "centroid_x":    cx,
        "centroid_y":    cy,
        "bbox_x":        x,
        "bbox_y":        y,
        "bbox_w":        w,
        "bbox_h":        h,
    }


def draw_border(mri_slice: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    """
    Dibuja el contorno del fémur sobre el corte MRI original.
    - Contorno en verde
    - Centroide en rojo
    - Bounding box en azul
    """
    img_color = cv2.cvtColor(normalize(mri_slice), cv2.COLOR_GRAY2BGR)
    binary    = (mask_slice > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img_color

    main_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(img_color, [main_contour], -1, (0, 255, 0), 1)

    M = cv2.moments(main_contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.circle(img_color, (cx, cy), 3, (0, 0, 255), -1)

    x, y, w, h = cv2.boundingRect(main_contour)
    cv2.rectangle(img_color, (x, y), (x + w, y + h), (255, 0, 0), 1)

    return img_color


def process_case(case_dir: Path, borders_dir: Path, writer: csv.DictWriter) -> tuple:
    """
    Procesa un caso completo: detecta fronteras en todos los cortes
    axiales donde hay fémur presente.
    """
    mri_path  = case_dir / "mri.nii.gz"
    seg_dir   = case_dir / "segmentations"
    left_path = seg_dir / "femur_left.nii.gz"
    right_path = seg_dir / "femur_right.nii.gz"

    if not mri_path.exists():
        log.warning("  ✗ Sin MRI: %s", case_dir.name)
        return 0, 1

    # Cargar MRI y máscaras disponibles
    mri_vol = nib.load(str(mri_path)).get_fdata()

    masks = {}
    for side, path in [("left", left_path), ("right", right_path)]:
        if path.exists():
            masks[side] = nib.load(str(path)).get_fdata()

    if not masks:
        log.warning("  ✗ Sin máscaras de fémur: %s", case_dir.name)
        return 0, 1

    case_out = borders_dir / case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    ok_count    = 0
    error_count = 0

    for side, mask_vol in masks.items():
        # Recorrer solo los cortes axiales donde hay fémur (máscara no vacía)
        z_slices = [z for z in range(mask_vol.shape[2])
                    if mask_vol[:, :, z].sum() > 0]

        # Tomar el corte central con más presencia de fémur
        if not z_slices:
            continue

        z_center = z_slices[len(z_slices) // 2]
        mri_slice  = mri_vol[:, :, z_center]
        mask_slice = mask_vol[:, :, z_center]

        features = extract_border_features(mask_slice)
        features["case"]  = case_dir.name
        features["side"]  = side
        features["slice"] = z_center

        fieldnames = [
            "case", "side", "slice", "status", "n_contours",
            "area_px", "perimeter_px", "circularity",
            "centroid_x", "centroid_y",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        ]
        for field in fieldnames:
            features.setdefault(field, "-")
        writer.writerow({k: features[k] for k in fieldnames})

        if features["status"] == "ok":
            # Guardar imagen con contorno dibujado
            out_img = draw_border(mri_slice, mask_slice)
            out_path = case_out / f"{side}_axial_z{z_center}.png"
            cv2.imwrite(str(out_path), out_img)
            ok_count += 1
        else:
            error_count += 1

    return ok_count, error_count


def detect_borders(
    femur_dir: Path   = FEMUR_DIR,
    borders_dir: Path = BORDERS_DIR,
    results_csv: Path = RESULTS_CSV,
) -> None:
    """Detecta fronteras del fémur en todos los casos disponibles."""

    cases = sorted([d for d in femur_dir.iterdir() if d.is_dir()])

    if not cases:
        log.warning("No se encontraron casos en %s", femur_dir)
        return

    log.info("Detectando fronteras en %d casos...", len(cases))
    borders_dir.mkdir(parents=True, exist_ok=True)
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case", "side", "slice", "status", "n_contours",
        "area_px", "perimeter_px", "circularity",
        "centroid_x", "centroid_y",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    ]

    total_ok    = 0
    total_error = 0

    with open(results_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, case_dir in enumerate(cases, start=1):
            log.info("Procesando %s ...", case_dir.name)
            ok, error = process_case(case_dir, borders_dir, writer)
            total_ok    += ok
            total_error += error

            if i % 5 == 0:
                log.info("  Procesados %d / %d casos...", i, len(cases))

    log.info("Detección de fronteras completa.")
    log.info("  ✓ Contornos detectados: %d", total_ok)
    log.info("  ✗ Con error           : %d", total_error)
    log.info("  ✓ Imágenes en         : %s", borders_dir)
    log.info("  ✓ CSV en              : %s", results_csv)


if __name__ == "__main__":
    detect_borders()