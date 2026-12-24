import pytest
from PIL import Image

from fototrampeo.recortes import LADO, MINIMO, caja_cuadrada, recortar


@pytest.mark.parametrize('bbox', [
    [0.4, 0.4, 0.2, 0.1],      # en el centro
    [0.0, 0.0, 0.1, 0.3],      # pegada a la esquina superior izquierda
    [0.9, 0.85, 0.1, 0.15],    # pegada a la esquina inferior derecha
    [0.0, 0.0, 1.0, 1.0],      # toda la foto
    [0.5, 0.5, 0.001, 0.001],  # un punto: se usa el lado mínimo
])
def test_la_caja_es_cuadrada_y_queda_dentro_de_la_foto(bbox):
    ancho, alto = 1920, 1080
    izq, arr, der, aba = caja_cuadrada(bbox, ancho, alto)
    assert der - izq == aba - arr
    assert 0 <= izq < der <= ancho and 0 <= arr < aba <= alto
    assert der - izq >= min(MINIMO, alto)


def test_la_caja_contiene_al_animal_con_margen():
    izq, arr, der, aba = caja_cuadrada([0.4, 0.4, 0.1, 0.1], 1000, 1000)
    assert izq <= 400 and arr <= 400 and der >= 500 and aba >= 500
    assert der - izq == 115  # lado mayor (100 px) más el 15 %


def test_recortar_devuelve_un_cuadrado_rgb_del_tamano_fijo():
    foto = Image.new('L', (640, 480), 128)  # foto nocturna en escala de grises
    r = recortar(foto, [0.2, 0.3, 0.3, 0.2])
    assert r.size == (LADO, LADO) and r.mode == 'RGB'


def test_el_recorte_muestra_lo_que_hay_dentro_de_la_caja():
    foto = Image.new('RGB', (400, 400), (0, 0, 0))
    foto.paste((255, 0, 0), (100, 100, 200, 200))  # «animal» rojo
    r = recortar(foto, [0.25, 0.25, 0.25, 0.25])
    assert r.getpixel((LADO // 2, LADO // 2)) == (255, 0, 0)
