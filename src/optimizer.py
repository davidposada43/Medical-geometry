"""
optimizer.py
Define perfiles de procesamiento para tres tipos de dispositivo:
  - smartphone : resolución 64x64,   precisión baja,  velocidad alta
  - tablet     : resolución 128x128, precisión media, velocidad media
  - laptop     : resolución 224x224, precisión alta,  velocidad normal

Los tres perfiles están disponibles simultáneamente para comparar
cómo varía la extracción geométrica según las capacidades del dispositivo.
"""

from dataclasses import dataclass


# ── Perfil de dispositivo ─────────────────────────────────────────────────────
@dataclass
class DeviceProfile:
    """
    Agrupa todos los parámetros de procesamiento para un dispositivo.
    """
    name: str               # nombre del perfil
    resolution: tuple       # tamaño al que se redimensiona antes de analizar
    blur_kernel: int        # tamaño del kernel de GaussianBlur (debe ser impar)
    min_contour_area: int   # área mínima para considerar un contorno válido
    save_visuals: bool      # si guarda imágenes con contornos dibujados
    batch_size: int         # cuántas imágenes procesar a la vez en memoria


# ── Perfiles predefinidos ─────────────────────────────────────────────────────
PROFILES = {
    "smartphone": DeviceProfile(
        name             = "smartphone",
        resolution       = (64, 64),
        blur_kernel      = 3,       # kernel pequeño, menos suavizado
        min_contour_area = 50,      # ignora contornos muy pequeños
        save_visuals     = True,    # guarda visuales para comparación
        batch_size       = 50,      # lotes pequeños (simula RAM limitada)
    ),
    "tablet": DeviceProfile(
        name             = "tablet",
        resolution       = (128, 128),
        blur_kernel      = 5,
        min_contour_area = 100,
        save_visuals     = True,
        batch_size       = 100,
    ),
    "laptop": DeviceProfile(
        name             = "laptop",
        resolution       = (224, 224),
        blur_kernel      = 5,
        min_contour_area = 200,
        save_visuals     = True,
        batch_size       = 200,
    ),
}


def get_profile(device: str) -> DeviceProfile:
    """
    Devuelve el perfil correspondiente al dispositivo solicitado.

    Uso:
        profile = get_profile("smartphone")
        profile = get_profile("tablet")
        profile = get_profile("laptop")
    """
    if device not in PROFILES:
        raise ValueError(
            f"Perfil '{device}' no reconocido. "
            f"Opciones válidas: {list(PROFILES.keys())}"
        )
    return PROFILES[device]


def get_all_profiles() -> dict:
    """Devuelve los tres perfiles para procesamiento comparativo."""
    return PROFILES


if __name__ == "__main__":
    for name, profile in PROFILES.items():
        print(f"\n── {name.upper()} ──────────────────────────")
        print(f"  Resolución       : {profile.resolution[0]}x{profile.resolution[1]} px")
        print(f"  Kernel blur      : {profile.blur_kernel}")
        print(f"  Área mín contorno: {profile.min_contour_area} px")
        print(f"  Tamaño de lote   : {profile.batch_size} imágenes")