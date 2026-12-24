"""Recorte del animal a partir de la caja del detector.

El mismo recorte se usa para entrenar y para clasificar, así el modelo ve en
producción lo mismo que vio al aprender.
"""
from PIL import Image

LADO = 256       # lado del recorte guardado (el modelo usa 224 tras recortar o redimensionar)
MARGEN = 1.15    # el cuadrado es 15 % más grande que el lado mayor de la caja: deja ver algo del entorno
MINIMO = 32      # lado mínimo en píxeles, para animales muy pequeños o lejanos


def caja_cuadrada(bbox, ancho, alto):
    """Convierte una caja [x, y, w, h] normalizada (formato MegaDetector) en un cuadrado en píxeles.

    El cuadrado se centra en la caja y, si se sale de la foto, se desplaza para quedar dentro.
    Devuelve (izquierda, arriba, derecha, abajo).
    """
    x, y, w, h = bbox
    cx, cy = (x + w / 2) * ancho, (y + h / 2) * alto
    lado = max(w * ancho, h * alto) * MARGEN
    lado = round(min(max(lado, MINIMO), ancho, alto))
    izq = round(cx - lado / 2)
    arr = round(cy - lado / 2)
    izq = min(max(izq, 0), ancho - lado)
    arr = min(max(arr, 0), alto - lado)
    return izq, arr, izq + lado, arr + lado


def recortar(imagen: Image.Image, bbox, lado=LADO) -> Image.Image:
    """Recorta el animal en un cuadrado de `lado` × `lado` píxeles, en RGB."""
    imagen = imagen.convert('RGB')
    return imagen.crop(caja_cuadrada(bbox, *imagen.size)).resize((lado, lado), Image.Resampling.BICUBIC)
