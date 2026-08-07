"""
preprocess.py
Estandariza las imágenes extraídas en processed/images/:
  - Convierte a escala de grises
  - Redimensiona a TARGET_SIZE (224x224 por defecto)
  - Normaliza píxeles a rango 0-255
  - Genera processing_log.csv con el resultado de cada imagen
"""

import logging
import csv
from pathlib import Path
from PIL import Image

# ── Rutas ────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
DATA_DIR      = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed" / "images"
LOG_PATH      = DATA_DIR / "processed" / "processing_log.csv"

# ── Parámetros ───────────────────────────────────────────────────────────────
TARGET_SIZE = (224, 224)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def preprocess_image(img_path: Path, target_size: tuple) -> tuple[str, str]:
    """
    Procesa una sola imagen: grayscale + resize.
    Devuelve (tamaño_original, status).
    Sobreescribe la imagen en su misma ubicación.
    """
    try:
        with Image.open(img_path) as img:
            original_size = f"{img.width}x{img.height}"

            # Convertir a escala de grises
            img = img.convert("L")

            # Redimensionar
            img = img.resize(target_size, Image.LANCZOS)

            # Guardar sobreescribiendo el archivo
            img.save(img_path, format="PNG")

        return original_size, "ok"

    except Exception as e:
        log.error("  ✗ Error procesando %s: %s", img_path.name, e)
        return "-", f"error: {e}"


def preprocess_all(
    processed_dir: Path = PROCESSED_DIR,
    log_path: Path = LOG_PATH,
    target_size: tuple = TARGET_SIZE,
) -> None:
    """Itera sobre todas las imágenes PNG y las estandariza."""

    images = sorted(processed_dir.rglob("*.png"))

    if not images:
        log.warning("No se encontraron imágenes en %s", processed_dir)
        return

    log.info("Iniciando preprocesamiento de %d imágenes...", len(images))

    ok_count    = 0
    error_count = 0

    # Abrir CSV de log
    with open(log_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_name", "status", "original_size", "processed_size"])

        for i, img_path in enumerate(images, start=1):
            original_size, status = preprocess_image(img_path, target_size)
            processed_size = f"{target_size[0]}x{target_size[1]}" if status == "ok" else "-"

            writer.writerow([img_path.name, status, original_size, processed_size])

            if status == "ok":
                ok_count += 1
            else:
                error_count += 1

            # Progreso cada 500 imágenes
            if i % 500 == 0:
                log.info("  Procesadas %d / %d imágenes...", i, len(images))

    log.info("Preprocesamiento completo.")
    log.info("  ✓ Exitosas : %d", ok_count)
    log.info("  ✗ Con error: %d", error_count)
    log.info("  Log guardado en: %s", log_path)


if __name__ == "__main__":
    preprocess_all()