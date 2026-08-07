"""
femur_axis.py
Detecta el eje longitudinal del fémur en cortes sagitales y coronales,
usando las máscaras de segmentación del dataset TotalSegmentator MRI.

El eje se detecta usando PCA (Análisis de Componentes Principales)
sobre los píxeles de la máscara: el primer componente principal
corresponde a la dirección de mayor varianza, que es el eje del hueso.

Para cada caso:
  - Lee femur_left.nii.gz y femur_right.nii.gz
  - Detecta el eje en el corte sagital central
  - Detecta el eje en el corte coronal central
  - Guarda imágenes con el eje dibujado en outputs/femur/axis/
  - Guarda ángulo y punto central en outputs/femur/axis/axis_results.csv
"""

import logging
import csv
import cv2
import numpy as np
import nibabel as nib
from pathlib import Path
from sklearn.decomposition import PCA

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
FEMUR_DIR   = DATA_DIR / "femur"
AXIS_DIR    = BASE_DIR / "outputs" / "femur" / "axis"
RESULTS_CSV = BASE_DIR / "outputs" / "femur" / "axis" / "axis_results.csv"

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


def detect_axis(mask_slice: np.ndarray) -> dict:
    """
    Detecta el eje principal del fémur en un corte 2D usando PCA.

    Cómo funciona PCA para detectar el eje:
    1. Toma todos los píxeles donde hay fémur (valor > 0)
    2. Los trata como puntos en un espacio 2D (fila, columna)
    3. PCA encuentra la dirección de mayor varianza = eje del hueso
    4. El ángulo de esa dirección respecto a la horizontal es el eje del fémur

    Devuelve el centroide, el ángulo y los extremos del eje.
    """
    # Obtener coordenadas de píxeles con fémur
    points = np.column_stack(np.where(mask_slice > 0))

    if len(points) < 10:
        return {"status": "pocos_puntos"}

    # Aplicar PCA
    pca = PCA(n_components=2)
    pca.fit(points)

    # Centroide (centro del fémur)
    centroid = pca.mean_
    cx, cy   = int(centroid[0]), int(centroid[1])

    # Dirección principal (eje del fémur)
    direction = pca.components_[0]

    # Ángulo del eje respecto a la horizontal (en grados)
    angle = np.degrees(np.arctan2(direction[0], direction[1]))

    # Calcular los extremos del eje para dibujarlo
    # La longitud es proporcional a la varianza (tamaño del hueso)
    length    = int(np.sqrt(pca.explained_variance_[0]) * 2)
    x1 = int(cx - direction[0] * length)
    y1 = int(cy - direction[1] * length)
    x2 = int(cx + direction[0] * length)
    y2 = int(cy + direction[1] * length)

    return {
        "status":    "ok",
        "centroid_x": cx,
        "centroid_y": cy,
        "angle_deg":  round(angle, 2),
        "axis_x1":    x1,
        "axis_y1":    y1,
        "axis_x2":    x2,
        "axis_y2":    y2,
        "n_points":   len(points),
    }


def draw_axis(mri_slice: np.ndarray, axis_data: dict) -> np.ndarray:
    """
    Dibuja el eje del fémur sobre el corte MRI:
    - Eje principal en amarillo
    - Centroide en rojo
    """
    img_color = cv2.cvtColor(normalize(mri_slice), cv2.COLOR_GRAY2BGR)

    if axis_data.get("status") != "ok":
        return img_color

    # Dibujar eje en amarillo
    p1 = (axis_data["axis_y1"], axis_data["axis_x1"])
    p2 = (axis_data["axis_y2"], axis_data["axis_x2"])
    cv2.line(img_color, p1, p2, (0, 255, 255), 2)

    # Centroide en rojo
    cx = axis_data["centroid_y"]
    cy = axis_data["centroid_x"]
    cv2.circle(img_color, (cx, cy), 4, (0, 0, 255), -1)

    # Ángulo en texto
    angle_text = f"{axis_data['angle_deg']}deg"
    cv2.putText(img_color, angle_text, (cx + 5, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    return img_color


def get_central_slice(mask_vol: np.ndarray, axis: int) -> tuple:
    """
    Encuentra el corte central con mayor presencia de fémur en el eje dado.
    axis=0 → sagital, axis=1 → coronal
    """
    # Sumar píxeles de fémur en cada corte
    sums = [mask_vol[i, :, :].sum() if axis == 0
            else mask_vol[:, i, :].sum()
            for i in range(mask_vol.shape[axis])]

    # Índice del corte con más fémur
    idx = int(np.argmax(sums))

    if axis == 0:
        return idx, mask_vol[idx, :, :]
    else:
        return idx, mask_vol[:, idx, :]


def process_case(case_dir: Path, axis_dir: Path, writer: csv.DictWriter) -> tuple:
    """Procesa un caso: detecta el eje en planos sagital y coronal."""

    mri_path   = case_dir / "mri.nii.gz"
    seg_dir    = case_dir / "segmentations"
    left_path  = seg_dir / "femur_left.nii.gz"
    right_path = seg_dir / "femur_right.nii.gz"

    if not mri_path.exists():
        log.warning("  ✗ Sin MRI: %s", case_dir.name)
        return 0, 1

    mri_vol = nib.load(str(mri_path)).get_fdata()

    masks = {}
    for side, path in [("left", left_path), ("right", right_path)]:
        if path.exists():
            masks[side] = nib.load(str(path)).get_fdata()

    if not masks:
        log.warning("  ✗ Sin máscaras: %s", case_dir.name)
        return 0, 1

    case_out = axis_dir / case_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    ok_count    = 0
    error_count = 0

    fieldnames = [
        "case", "side", "plane", "slice_idx", "status",
        "centroid_x", "centroid_y", "angle_deg",
        "axis_x1", "axis_y1", "axis_x2", "axis_y2", "n_points",
    ]

    for side, mask_vol in masks.items():
        for plane, axis_idx in [("sagital", 0), ("coronal", 1)]:

            # Obtener corte con más fémur
            slice_idx, mask_slice = get_central_slice(mask_vol, axis_idx)
            mri_slice = (mri_vol[slice_idx, :, :] if axis_idx == 0
                         else mri_vol[:, slice_idx, :])

            # Detectar eje
            axis_data = detect_axis(mask_slice)
            axis_data["case"]      = case_dir.name
            axis_data["side"]      = side
            axis_data["plane"]     = plane
            axis_data["slice_idx"] = slice_idx

            for field in fieldnames:
                axis_data.setdefault(field, "-")
            writer.writerow({k: axis_data[k] for k in fieldnames})

            if axis_data["status"] == "ok":
                # Guardar imagen con eje dibujado
                out_img  = draw_axis(mri_slice, axis_data)
                out_path = case_out / f"{side}_{plane}_z{slice_idx}.png"
                cv2.imwrite(str(out_path), out_img)
                ok_count += 1
            else:
                error_count += 1

    return ok_count, error_count


def detect_axis_all(
    femur_dir: Path   = FEMUR_DIR,
    axis_dir: Path    = AXIS_DIR,
    results_csv: Path = RESULTS_CSV,
) -> None:
    """Detecta el eje del fémur en todos los casos disponibles."""

    cases = sorted([d for d in femur_dir.iterdir() if d.is_dir()])

    if not cases:
        log.warning("No se encontraron casos en %s", femur_dir)
        return

    log.info("Detectando eje del fémur en %d casos...", len(cases))
    axis_dir.mkdir(parents=True, exist_ok=True)
    results_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case", "side", "plane", "slice_idx", "status",
        "centroid_x", "centroid_y", "angle_deg",
        "axis_x1", "axis_y1", "axis_x2", "axis_y2", "n_points",
    ]

    total_ok    = 0
    total_error = 0

    with open(results_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, case_dir in enumerate(cases, start=1):
            log.info("Procesando %s ...", case_dir.name)
            ok, error = process_case(case_dir, axis_dir, writer)
            total_ok    += ok
            total_error += error

            if i % 5 == 0:
                log.info("  Procesados %d / %d casos...", i, len(cases))

    log.info("Detección de eje completa.")
    log.info("  ✓ Ejes detectados: %d", total_ok)
    log.info("  ✗ Con error      : %d", total_error)
    log.info("  ✓ Imágenes en    : %s", axis_dir)
    log.info("  ✓ CSV en         : %s", results_csv)


if __name__ == "__main__":
    detect_axis_all()