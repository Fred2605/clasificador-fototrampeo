"""Prueba el flujo completo con un detector falso y un modelo pequeño sin entrenar.

No baja nada de internet: el modelo se crea con pesos al azar y luego se fuerzan sus salidas.
"""
import csv
import json

import pytest
import torch
from PIL import Image

from fototrampeo import clasificar as C
from fototrampeo import modelo as M
from fototrampeo.especies import CLAVES


class DetectorFalso:
    def __init__(self, detecciones):
        self.detecciones = detecciones

    def detectar(self, imagen):
        return self.detecciones


class ClasificadorFijo:
    """Devuelve, en orden, las probabilidades indicadas para cada recorte."""

    def __init__(self, *salidas):
        self.salidas = list(salidas)
        self.recortes = []

    def probabilidades(self, recortes):
        self.recortes += recortes
        return [self.salidas.pop(0) for _ in recortes]


def probs(**valores):
    resto = (1 - sum(valores.values())) / (len(CLAVES) - len(valores))
    return {c: valores.get(c, resto) for c in CLAVES}


FOTO = Image.new('RGB', (800, 600), (40, 60, 40))


def test_un_animal_seguro_recibe_su_especie_y_las_alternativas():
    det = DetectorFalso([{'categoria': 'animal', 'conf': 0.93, 'bbox': [0.1, 0.2, 0.3, 0.3]}])
    clf = ClasificadorFijo(probs(sajino=0.86, huangana=0.1))
    [d] = C.clasificar_foto(FOTO, det, clf)
    assert d.clase == 'sajino' and d.confianza == pytest.approx(0.86) and d.conf_detector == 0.93
    assert [c for c, _ in d.alternativas][:2] == ['sajino', 'huangana']
    assert clf.recortes[0].size == (256, 256)


def test_las_falsas_alarmas_y_lo_que_no_pasa_el_umbral_se_descartan():
    det = DetectorFalso([
        {'categoria': 'animal', 'conf': 0.45, 'bbox': [0.1, 0.1, 0.2, 0.2]},   # el clasificador dice «sin animal»
        {'categoria': 'animal', 'conf': 0.10, 'bbox': [0.5, 0.5, 0.2, 0.2]},   # bajo el umbral del detector
    ])
    clf = ClasificadorFijo(probs(vacio=0.9))
    assert C.clasificar_foto(FOTO, det, clf) == []
    assert len(clf.recortes) == 1  # el de confianza 0,10 ni siquiera se clasifica
    assert C.resumen([]) == 'Sin animales'


def test_si_el_modelo_duda_queda_como_no_identificado():
    det = DetectorFalso([{'categoria': 'animal', 'conf': 0.8, 'bbox': [0.1, 0.1, 0.2, 0.2]}])
    [d] = C.clasificar_foto(FOTO, det, ClasificadorFijo(probs(tigrillo=0.35, manco=0.3)))
    assert d.clase == 'no_identificado' and d.nombre == 'No identificado'
    assert d.alternativas[0][0] == 'tigrillo'


def test_personas_y_vehiculos_pasan_sin_clasificar_y_el_resumen_cuenta():
    det = DetectorFalso([
        {'categoria': 'persona', 'conf': 0.9, 'bbox': [0.1, 0.1, 0.2, 0.5]},
        {'categoria': 'animal', 'conf': 0.9, 'bbox': [0.5, 0.5, 0.2, 0.2]},
        {'categoria': 'animal', 'conf': 0.8, 'bbox': [0.7, 0.5, 0.2, 0.2]},
    ])
    dets = C.clasificar_foto(FOTO, det, ClasificadorFijo(probs(sajino=0.97), probs(sajino=0.95)))
    assert [d.clase for d in dets] == ['sajino', 'sajino', 'persona']
    assert C.resumen(dets) == '2 × Sajino (pecarí de collar); Persona'


def test_guardar_y_cargar_un_modelo_conserva_las_clases_y_las_salidas(tmp_path):
    torch.manual_seed(0)
    red = M.crear('resnet10t', len(CLAVES), preentrenado=False)
    ruta = tmp_path / 'm.pt'
    M.guardar(ruta, red, 'resnet10t', CLAVES, {'epoca': 3})
    clf = M.Clasificador(ruta, dispositivo='cpu')
    assert clf.clases == list(CLAVES)
    p = clf.predecir(Image.new('RGB', (256, 256), (120, 90, 60)))
    assert set(p) == set(CLAVES) and sum(p.values()) == pytest.approx(1, abs=1e-5)
    x = M.transformacion_evaluacion()(Image.new('RGB', (256, 256), (120, 90, 60))).unsqueeze(0)
    red.eval()
    with torch.no_grad():
        esperado = red(x).softmax(1)[0]
    assert [p[c] for c in CLAVES] == pytest.approx(esperado.tolist(), abs=1e-5)


def test_la_linea_de_comandos_escribe_un_csv_por_foto(tmp_path, monkeypatch):
    for nombre in ('a.jpg', 'b.JPG'):
        FOTO.save(tmp_path / nombre)
    (tmp_path / 'notas.txt').write_text('no es una foto')

    class Det(DetectorFalso):
        def __init__(self):
            super().__init__([{'categoria': 'animal', 'conf': 0.9, 'bbox': [0.1, 0.1, 0.3, 0.3]}])

    class Clf(ClasificadorFijo):
        def __init__(self, ruta):
            super().__init__(probs(majaz=0.9), probs(vacio=0.8))

    import fototrampeo.detector
    import fototrampeo.modelo
    monkeypatch.setattr(fototrampeo.detector, 'MegaDetector', Det)
    monkeypatch.setattr(fototrampeo.modelo, 'Clasificador', Clf)
    monkeypatch.setattr(C, 'obtener_modelo', lambda ruta: 'modelo.pt')
    salida = tmp_path / 'r.csv'
    C.main([str(tmp_path), '--salida', str(salida)])
    with open(salida, encoding='utf-8') as fh:
        filas = list(csv.DictReader(fh))
    assert [f['resumen'] for f in filas] == ['Majaz (paca)', 'Sin animales']
    assert json.loads(filas[0]['detalle'])[0]['clase'] == 'majaz'
