"""
read_mri.py
Lee los archivos .nii.gz del dataset TotalSegmentator MRI y extrae
los tres planos anatómicos de cada caso:
  - Axial    (corte horizontal, vista desde arriba)
  - Sagital  (corte lateral, vista desde el lado)
  - Coronal  (corte frontal, vista desde el frente)

Guarda los cortes como PNG en outputs/femur/slices/<caso>/
y genera un slices_log.csv con los metadatos de cada caso.
"""

import logging
import csv
import cv2
import numpy as np
import nibabel as nib
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
FEMUR_DIR  = DATA_DIR / "femur"
OUTPUT_DIR = BASE_DIR / "outputs" / "femur" / "slices"
LOG_CSV    = BASE_DIR / "outputs" / "femur" / "slices_log.csv"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def normalize(slice_2d: np.ndarray) -> np.ndarray:
    """
    Normaliza un corte 2D al rango 0-255 para guardarlo como PNG.
    Las imágenes MRI tienen valores de intensidad variables según el scanner,
    por eso hay que normalizarlas antes de visualizarlas.
    """
    slice_2d = slice_2d.astype(np.float32)
    min_val, max_val = slice_2d.min(), slice_2d.max()
    if max_val - min_val == 0:
        return np.zeros_like(slice_2d, dtype=np.uint8)
    normalized = (slice_2d - min_val) / (max_val - min_val) * 255
    return normalized.astype(np.uint8)


def extract_slices(volume: np.ndarray) -> dict:
    """
    Extrae el corte central de cada plano anatómico del volumen 3D.

    Un volumen MRI es un array 3D con forma (X, Y, Z):
      - Axial    → corte en el eje Z (horizontal)
      - Sagital  → corte en el eje X (lateral)
      - Coronal  → corte en el eje Y (frontal)
    """
    x, y, z = volume.shape

    axial   = volume[:, :, z // 2]   # corte central en Z
    sagital = volume[x // 2, :, :]   # corte central en X
    coronal = volume[:, y // 2, :]   # corte central en Y

    return {
        "axial":   normalize(axial),
        "sagital": normalize(sagital),
        "coronal": normalize(coronal),
    }


def read_case(case_dir: Path, output_dir: Path) -> dict:
    """
    Procesa un caso: lee el MRI, extrae los 3 planos y los guarda como PNG.
    Devuelve un diccionario con los metadatos del caso.
    """
    mri_path = case_dir / "mri.nii.gz"

    if not mri_path.exists():
        log.warning("  ✗ No se encontró mri.nii.gz en %s", case_dir.name)
        return {"case": case_dir.name, "status": "sin_mri"}

    # Cargar volumen NIfTI
    img    = nib.load(str(mri_path))
    volume = img.get_fdata()
    header = img.header

    # Extraer cortes centrales
    slices = extract_slices(volume)

    # Guardar cada plano como PNG
    case_out = output_dir / case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    for plane, img_array in slices.items():
        out_path = case_out / f"{plane}.png"
        cv2.imwrite(str(out_path), img_array)

    # Metadatos del volumen
    shape   = volume.shape
    spacing = header.get_zooms()

    log.info("  ✓ %s → %s px, spacing %.2f x %.2f x %.2f mm",
             case_dir.name, str(shape),
             spacing[0], spacing[1], spacing[2])

    return {
        "case":      case_dir.name,
        "status":    "ok",
        "dim_x":     shape[0],
        "dim_y":     shape[1],
        "dim_z":     shape[2],
        "spacing_x": round(spacing[0], 3),
        "spacing_y": round(spacing[1], 3),
        "spacing_z": round(spacing[2], 3),
    }


def read_all(
    femur_dir: Path  = FEMUR_DIR,
    output_dir: Path = OUTPUT_DIR,
    log_csv: Path    = LOG_CSV,
) -> None:
    """Procesa todos los casos disponibles en femur_dir."""

    cases = sorted([d for d in femur_dir.iterdir() if d.is_dir()])

    if not cases:
        log.warning("No se encontraron casos en %s", femur_dir)
        return

    log.info("Procesando %d casos...", len(cases))
    output_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case", "status",
        "dim_x", "dim_y", "dim_z",
        "spacing_x", "spacing_y", "spacing_z",
    ]

    ok_count    = 0
    error_count = 0

    with open(log_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, case_dir in enumerate(cases, start=1):
            result = read_case(case_dir, output_dir)

            for field in fieldnames:
                result.setdefault(field, "-")

            writer.writerow({k: result[k] for k in fieldnames})

            if result["status"] == "ok":
                ok_count += 1
            else:
                error_count += 1

            if i % 5 == 0:
                log.info("  Procesados %d / %d casos...", i, len(cases))

    log.info("Lectura completa.")
    log.info("  ✓ Exitosos : %d", ok_count)
    log.info("  ✗ Con error: %d", error_count)
    log.info("  ✓ Planos guardados en: %s", output_dir)
    log.info("  ✓ Log guardado en    : %s", log_csv)


if __name__ == "__main__":
    read_all()