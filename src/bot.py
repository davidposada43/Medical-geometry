"""
bot.py
Automatiza la extracción de características geométricas
para los tres perfiles de dispositivo (smartphone, tablet, laptop).

Para cada perfil:
  1. Redimensiona las imágenes al tamaño del perfil
  2. Extrae características geométricas
  3. Guarda resultados en outputs/<dispositivo>/geometry_results.csv
  4. Guarda imágenes con contornos en outputs/<dispositivo>/contours/

Uso:
    python -m src.bot                    # procesa los 3 perfiles
    python -m src.bot --device laptop    # procesa solo un perfil
"""

import logging
import csv
import argparse
import cv2
import numpy as np
from pathlib import Path

from optimizer import get_all_profiles, get_profile, DeviceProfile

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "images"
OUTPUTS_DIR   = BASE_DIR / "outputs"

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def extract_features(img: np.ndarray, profile: DeviceProfile) -> dict:
    """
    Extrae características geométricas de una imagen ya cargada,
    usando los parámetros del perfil del dispositivo.
    """
    # Redimensionar al tamaño del perfil
    img_resized = cv2.resize(img, profile.resolution, interpolation=cv2.INTER_AREA)

    # Suavizar con el kernel del perfil
    blurred = cv2.GaussianBlur(img_resized, (profile.blur_kernel, profile.blur_kernel), 0)

    # Umbralización de Otsu
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Detectar contornos
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filtrar contornos por área mínima del perfil
    contours = [c for c in contours if cv2.contourArea(c) >= profile.min_contour_area]

    if not contours:
        return {"status": "sin_contornos"}

    # Contorno principal
    main_contour = max(contours, key=cv2.contourArea)

    area      = cv2.contourArea(main_contour)
    perimeter = cv2.arcLength(main_contour, closed=True)

    circularity = 0.0
    if perimeter > 0:
        circularity = round((4 * np.pi * area) / (perimeter ** 2), 4)

    M  = cv2.moments(main_contour)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0

    x, y, w, h = cv2.boundingRect(main_contour)

    return {
        "status":         "ok",
        "resolution":     f"{profile.resolution[0]}x{profile.resolution[1]}",
        "n_contours":     len(contours),
        "area_px":        round(area, 2),
        "perimeter_px":   round(perimeter, 2),
        "circularity":    circularity,
        "centroid_x":     cx,
        "centroid_y":     cy,
        "bbox_x":         x,
        "bbox_y":         y,
        "bbox_w":         w,
        "bbox_h":         h,
    }


def draw_and_save(img: np.ndarray, features: dict, out_path: Path) -> None:
    """Dibuja contornos, centroide y bounding box sobre la imagen y la guarda."""
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Redibujar contorno sobre la imagen redimensionada
    blurred   = cv2.GaussianBlur(img, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(img_color, [main_contour], -1, (0, 255, 0), 1)  # verde

    # Centroide en rojo
    cx, cy = features.get("centroid_x", 0), features.get("centroid_y", 0)
    cv2.circle(img_color, (cx, cy), 2, (0, 0, 255), -1)

    # Bounding box en azul
    x = features.get("bbox_x", 0)
    y = features.get("bbox_y", 0)
    w = features.get("bbox_w", 0)
    h = features.get("bbox_h", 0)
    cv2.rectangle(img_color, (x, y), (x + w, y + h), (255, 0, 0), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img_color)


def run_profile(profile: DeviceProfile, processed_dir: Path, outputs_dir: Path) -> None:
    """Ejecuta la extracción geométrica completa para un perfil."""

    log.info("=" * 55)
    log.info("Procesando perfil: %s (%dx%d px)",
             profile.name.upper(), *profile.resolution)
    log.info("=" * 55)

    images = sorted(processed_dir.glob("*.png"))
    if not images:
        log.warning("No se encontraron imágenes en %s", processed_dir)
        return

    # Carpetas de salida del perfil
    profile_dir  = outputs_dir / profile.name
    contours_dir = profile_dir / "contours"
    results_csv  = profile_dir / "geometry_results.csv"
    profile_dir.mkdir(parents=True, exist_ok=True)
    contours_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_name", "status", "resolution", "n_contours",
        "area_px", "perimeter_px", "circularity",
        "centroid_x", "centroid_y",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    ]

    ok_count    = 0
    error_count = 0

    with open(results_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                error_count += 1
                continue

            features = extract_features(img, profile)
            features["image_name"] = img_path.name

            for field in fieldnames:
                features.setdefault(field, "-")

            writer.writerow({k: features[k] for k in fieldnames})

            if features["status"] == "ok" and profile.save_visuals:
                img_resized = cv2.resize(img, profile.resolution, interpolation=cv2.INTER_AREA)
                draw_and_save(img_resized, features, contours_dir / img_path.name)
                ok_count += 1
            elif features["status"] != "ok":
                error_count += 1

            if i % 500 == 0:
                log.info("  Procesadas %d / %d ...", i, len(images))

    log.info("Perfil %s completo.", profile.name.upper())
    log.info("  ✓ Exitosas : %d", ok_count)
    log.info("  ✗ Errores  : %d", error_count)
    log.info("  ✓ CSV      : %s", results_csv)


def run_bot(device: str = None) -> None:
    """
    Punto de entrada principal del bot.
    Si device=None procesa los 3 perfiles, si no solo el indicado.
    """
    if device:
        profiles = {device: get_profile(device)}
    else:
        profiles = get_all_profiles()

    log.info("Bot iniciado. Perfiles a procesar: %s", list(profiles.keys()))

    for profile in profiles.values():
        run_profile(profile, PROCESSED_DIR, OUTPUTS_DIR)

    log.info("Bot finalizado. Resultados en: %s", OUTPUTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bot de extracción geométrica")
    parser.add_argument(
        "--device",
        choices=["smartphone", "tablet", "laptop"],
        default=None,
        help="Perfil de dispositivo. Si no se especifica, procesa los 3.",
    )
    args = parser.parse_args()
    run_bot(device=args.device)