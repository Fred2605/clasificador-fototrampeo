"""Clasifica fotos de cámaras trampa en dos pasos: detector y clasificador de especies.

  python -m fototrampeo.clasificar CARPETA_O_FOTOS... [--salida resultados.csv]

1. MegaDetector busca animales, personas y vehículos en la foto.
2. Cada animal se recorta y el clasificador dice la especie. Si el recorte resulta ser una
   falsa alarma (hojas, troncos, sombras), se descarta; si el modelo no está seguro, queda
   como «No identificado» para que lo revise una persona.
"""
import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .especies import POR_CLAVE
from .recortes import recortar

UMBRAL_DETECTOR = 0.2   # el umbral que recomienda MegaDetector v5
UMBRAL_ESPECIE = 0.5    # por debajo, la especie queda como «No identificado»
EXTENSIONES = {'.jpg', '.jpeg', '.png'}
RAIZ = Path(__file__).resolve().parents[1]
MODELO_POR_DEFECTO = RAIZ / 'modelos' / 'clasificador.pt'
URL_MODELO = 'https://github.com/Fred2605/clasificador-fototrampeo/releases/latest/download/clasificador.pt'

ETIQUETAS = {'persona': 'Persona', 'vehiculo': 'Vehículo', 'no_identificado': 'No identificado'}


def etiqueta(clase):
    return ETIQUETAS.get(clase) or POR_CLAVE[clase].etiqueta


@dataclass
class Deteccion:
    clase: str                 # clave de especie, 'persona', 'vehiculo' o 'no_identificado'
    confianza: float           # del clasificador (animales) o del detector (personas y vehículos)
    conf_detector: float
    bbox: list                 # [x, y, ancho, alto], normalizado de 0 a 1
    alternativas: list = field(default_factory=list)   # [(clase, probabilidad)], las 3 más probables

    @property
    def nombre(self):
        return etiqueta(self.clase)


def clasificar_foto(imagen, detector, clasificador, umbral_detector=UMBRAL_DETECTOR, umbral_especie=UMBRAL_ESPECIE):
    imagen = ImageOps.exif_transpose(imagen).convert('RGB')
    detecciones = [d for d in detector.detectar(imagen) if d['conf'] >= umbral_detector]
    animales = [d for d in detecciones if d['categoria'] == 'animal']
    probs = clasificador.probabilidades([recortar(imagen, d['bbox']) for d in animales])
    salida = []
    for d, p in zip(animales, probs, strict=True):
        orden = sorted(p.items(), key=lambda kv: -kv[1])
        clase, conf = orden[0]
        if clase == 'vacio':
            continue  # falsa alarma del detector
        alternativas = [(c, round(v, 4)) for c, v in orden[:3]]
        if conf < umbral_especie:
            clase = 'no_identificado'
        salida.append(Deteccion(clase, round(conf, 4), round(d['conf'], 4), d['bbox'], alternativas))
    for d in detecciones:
        if d['categoria'] in ('persona', 'vehiculo'):
            salida.append(Deteccion(d['categoria'], round(d['conf'], 4), round(d['conf'], 4), d['bbox']))
    return sorted(salida, key=lambda d: -d.confianza)


def resumen(detecciones):
    """Texto corto para una foto: «Sin animales» o «2 × Sajino (pecarí de collar)»."""
    if not detecciones:
        return 'Sin animales'
    n = Counter(d.clase for d in detecciones)
    return '; '.join(f'{k} × {etiqueta(c)}' if k > 1 else etiqueta(c) for c, k in n.most_common())


def obtener_modelo(ruta=None):
    """Devuelve la ruta del modelo; si no está, lo baja de la última versión publicada en GitHub."""
    ruta = Path(ruta) if ruta else MODELO_POR_DEFECTO
    if not ruta.exists():
        if ruta != MODELO_POR_DEFECTO:
            sys.exit(f'No existe el modelo {ruta}')
        print('Descargando el modelo de', URL_MODELO, file=sys.stderr)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL_MODELO, ruta)
    return ruta


def fotos_de(entradas):
    for e in map(Path, entradas):
        if e.is_dir():
            yield from sorted(p for p in e.rglob('*') if p.suffix.lower() in EXTENSIONES)
        elif e.suffix.lower() in EXTENSIONES:
            yield e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('entradas', nargs='+', help='fotos o carpetas (se recorren con sus subcarpetas)')
    ap.add_argument('--salida', default='resultados.csv')
    ap.add_argument('--modelo', default=None, help='modelo del clasificador (.pt)')
    ap.add_argument('--umbral-especie', type=float, default=UMBRAL_ESPECIE)
    a = ap.parse_args(argv)

    from .detector import MegaDetector
    from .modelo import Clasificador
    fotos = list(fotos_de(a.entradas))
    if not fotos:
        sys.exit('No encontré fotos .jpg, .jpeg ni .png')
    detector, clasificador = MegaDetector(), Clasificador(obtener_modelo(a.modelo))
    total = Counter()
    with open(a.salida, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['archivo', 'resumen', 'animales', 'especie_principal', 'confianza', 'detalle'])
        for i, ruta in enumerate(fotos, 1):
            with Image.open(ruta) as img:
                dets = clasificar_foto(img, detector, clasificador, umbral_especie=a.umbral_especie)
            principal = dets[0] if dets else None
            total.update(d.clase for d in dets)
            total['__fotos_vacias'] += not dets
            w.writerow([ruta, resumen(dets), sum(d.clase not in ('persona', 'vehiculo') for d in dets),
                        principal.nombre if principal else '', round(principal.confianza, 3) if principal else '',
                        json.dumps([asdict(d) for d in dets], ensure_ascii=False)])
            print(f'[{i}/{len(fotos)}] {ruta.name}: {resumen(dets)}', file=sys.stderr)
    vacias = total.pop('__fotos_vacias')
    print(f'\n{len(fotos)} fotos, {vacias} sin animales. Resultados en {a.salida}')
    for c, n in total.most_common():
        print(f'  {etiqueta(c)}: {n}')


if __name__ == '__main__':
    main()
