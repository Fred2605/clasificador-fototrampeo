"""Arma la carpeta que se sube a Hugging Face Spaces: la demo, el paquete y las fotos de ejemplo.

  python scripts/armar_space.py ../space-fototrampeo

El modelo no se copia: la demo lo baja de la última versión publicada en GitHub.
"""
import argparse
import shutil
from pathlib import Path

import gradio

RAIZ = Path(__file__).resolve().parents[1]
FICHA = """---
title: Clasificador de fototrampeo
emoji: 🐾
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: {version}
app_file: app.py
pinned: false
license: mit
short_description: Fauna del bosque tropical en fotos de cámaras trampa
---

Demo de [clasificador-fototrampeo](https://github.com/Fred2605/clasificador-fototrampeo):
MegaDetector encuentra a los animales y una red entrenada con Orinoquía Camera Traps dice la especie.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('destino')
    destino = Path(ap.parse_args().destino)
    destino.mkdir(parents=True, exist_ok=True)
    shutil.copy(RAIZ / 'demo' / 'app.py', destino / 'app.py')
    for nombre in ('requirements.txt', 'packages.txt'):  # packages.txt: libGL para OpenCV, que usa MegaDetector
        shutil.copy(RAIZ / 'demo' / nombre, destino / nombre)
    shutil.copytree(RAIZ / 'demo' / 'ejemplos', destino / 'ejemplos', dirs_exist_ok=True)
    shutil.copytree(RAIZ / 'fototrampeo', destino / 'fototrampeo', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    (destino / 'README.md').write_text(FICHA.format(version=gradio.__version__), encoding='utf-8')
    print('Listo:', destino)


if __name__ == '__main__':
    main()
