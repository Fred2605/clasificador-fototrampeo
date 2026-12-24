"""Elige las fotos de ejemplo de la demo: una por especie, de las cámaras de prueba.

Se eligen por lo visible que está el animal (confianza del detector y tamaño de la caja, y
mejor si el animal sale entero, sin tocar el borde de la foto), no por si el modelo acierta.
Se guardan reducidas a 1600 px de ancho en demo/ejemplos/.
"""
import csv
import io
import urllib.request
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / 'demo' / 'ejemplos'
URL_FOTOS = 'https://storage.googleapis.com/public-datasets-lila/orinoquia-camera-traps/public/'
ESPECIES = ['sachavaca', 'huangana', 'tigrillo', 'oso_hormiguero', 'achuni', 'paujil', 'majaz', 'manco']


def entero(f, borde=0.005):
    x, y, w, h = (float(f[k]) for k in 'xywh')
    return x > borde and y > borde and x + w < 1 - borde and y + h < 1 - borde


def main():
    with open(RAIZ / 'datos' / 'manifiesto.csv', encoding='utf-8') as fh:
        prueba = [f for f in csv.DictReader(fh) if f['particion'] == 'prueba']
    DESTINO.mkdir(parents=True, exist_ok=True)
    for clase in ESPECIES:
        filas = [f for f in prueba if f['clase'] == clase]
        filas = [f for f in filas if entero(f)] or filas
        mejor = max(filas, key=lambda f: float(f['conf']) * min(float(f['w']) * float(f['h']), 0.15))
        req = urllib.request.Request(URL_FOTOS + mejor['archivo'], headers={'User-Agent': 'clasificador-fototrampeo'})
        with urllib.request.urlopen(req, timeout=90) as r:
            foto = Image.open(io.BytesIO(r.read())).convert('RGB')
        foto.thumbnail((1600, 1600))
        foto.save(DESTINO / f'{clase}.jpg', quality=85)
        print(f"{clase:15s} {mejor['archivo']}  cámara {mejor['ubicacion']}  conf {mejor['conf']}")


if __name__ == '__main__':
    main()
