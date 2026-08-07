"""
extractor.py
Extrae características geométricas de imágenes médicas (radiografías):
  - Contornos
  - Área
  - Perímetro
  - Circularidad
  - Centroide
  - Bounding box

Guarda los resultados en outputs/geometry_results.csv y
las imágenes con contornos dibujados en outputs/contours/.
"""

import logging
import csv
import cv2
import numpy as np
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "images"
OUTPUTS_DIR   = BASE_DIR / "outputs"
CONTOURS_DIR  = OUTPUTS_DIR / "contours"
RESULTS_CSV   = OUTPUTS_DIR / "geometry_results.csv"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def extract_features(img_path: Path) -> dict:
    """
    Extrae características geométricas de una sola imagen.
    Devuelve un diccionario con todas las métricas.
    """
    # Cargar imagen en escala de grises
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"status": "error", "reason": "no se pudo cargar"}

    # ── Preprocesamiento para detección de contornos ──────────────────────────

    # Suavizar para reducir ruido
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # Umbralización de Otsu: detecta automáticamente el umbral óptimo
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Detectar contornos
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {"status": "sin_contornos"}

    # Tomar el contorno más grande (estructura principal)
    main_contour = max(contours, key=cv2.contourArea)

    # ── Métricas geométricas ──────────────────────────────────────────────────

    area      = cv2.contourArea(main_contour)
    perimeter = cv2.arcLength(main_contour, closed=True)

    # Circularidad: 1.0 = círculo perfecto, menor = más irregular
    circularity = 0.0
    if perimeter > 0:
        circularity = round((4 * np.pi * area) / (perimeter ** 2), 4)

    # Centroide (centro geométrico)
    M  = cv2.moments(main_contour)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0

    # Bounding box (rectángulo mínimo que encierra el contorno)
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


def draw_contours(img_path: Path, out_path: Path) -> None:
    """
    Dibuja el contorno principal sobre la imagen original
    y la guarda en out_path.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return

    blurred   = cv2.GaussianBlur(img, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return

    # Convertir a BGR para dibujar en color sobre imagen gris
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    main_contour = max(contours, key=cv2.contourArea)

    # Contorno principal en verde
    cv2.drawContours(img_color, [main_contour], -1, (0, 255, 0), 1)

    # Centroide en rojo
    M  = cv2.moments(main_contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.circle(img_color, (cx, cy), 3, (0, 0, 255), -1)

    # Bounding box en azul
    x, y, w, h = cv2.boundingRect(main_contour)
    cv2.rectangle(img_color, (x, y), (x + w, y + h), (255, 0, 0), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img_color)


def extract_all(
    processed_dir: Path = PROCESSED_DIR,
    contours_dir: Path  = CONTOURS_DIR,
    results_csv: Path   = RESULTS_CSV,
) -> None:
    """Procesa todas las imágenes y guarda resultados."""

    images = sorted(processed_dir.glob("*.png"))

    if not images:
        log.warning("No se encontraron imágenes en %s", processed_dir)
        return

    log.info("Extrayendo características de %d imágenes...", len(images))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    contours_dir.mkdir(parents=True, exist_ok=True)

    ok_count    = 0
    error_count = 0

    with open(results_csv, "w", newline="") as csvfile:
        fieldnames = [
            "image_name", "status", "n_contours",
            "area_px", "perimeter_px", "circularity",
            "centroid_x", "centroid_y",
            "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, img_path in enumerate(images, start=1):
            features = extract_features(img_path)
            features["image_name"] = img_path.name

            # Rellenar campos faltantes si hubo error
            for field in fieldnames:
                features.setdefault(field, "-")

            writer.writerow({k: features[k] for k in fieldnames})

            if features["status"] == "ok":
                ok_count += 1
                # Guardar imagen con contornos dibujados
                draw_contours(img_path, contours_dir / img_path.name)
            else:
                error_count += 1

            if i % 500 == 0:
                log.info("  Procesadas %d / %d imágenes...", i, len(images))

    log.info("Extracción completa.")
    log.info("  ✓ Exitosas  : %d", ok_count)
    log.info("  ✗ Con error : %d", error_count)
    log.info("  ✓ CSV guardado en   : %s", results_csv)
    log.info("  ✓ Contornos en      : %s", contours_dir)


if __name__ == "__main__":
    extract_all()