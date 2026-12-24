"""Primer paso: MegaDetector v5a encuentra animales, personas y vehículos.

Se importa solo al usarlo, así el resto del paquete (y sus pruebas) funciona sin instalarlo.
MegaDetector: https://github.com/agentmorris/MegaDetector (licencia MIT); para correr usa
YOLOv5, que tiene licencia AGPL-3.0. La primera vez baja sus pesos (unos 280 MB).
"""
CATEGORIAS = {'1': 'animal', '2': 'persona', '3': 'vehiculo'}


class MegaDetector:
    def __init__(self, version='MDV5A', umbral_minimo=0.05):
        import torch
        from megadetector.detection.run_detector import load_detector

        # Sin GPU visible, torch.cuda.is_available() puede dar True igual y MegaDetector intentaría usar CUDA
        self.modelo = load_detector(version, force_cpu=torch.cuda.device_count() == 0)
        self.umbral_minimo = umbral_minimo

    def detectar(self, imagen):
        """Devuelve [{'categoria', 'conf', 'bbox'}] con bbox = [x, y, ancho, alto] normalizado."""
        r = self.modelo.generate_detections_one_image(imagen, image_id='foto', detection_threshold=self.umbral_minimo)
        return [{'categoria': CATEGORIAS[d['category']], 'conf': float(d['conf']), 'bbox': [float(v) for v in d['bbox']]}
                for d in r.get('detections') or []]
