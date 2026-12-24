"""Clasificador de especies: crear, guardar, cargar y predecir sobre recortes."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

ENTRADA = 224
MEDIA = (0.485, 0.456, 0.406)   # normalización de ImageNet, con la que se preentrenaron las redes
DESVIO = (0.229, 0.224, 0.225)


def crear(arquitectura: str, n_clases: int, preentrenado: bool = True):
    import timm
    return timm.create_model(arquitectura, pretrained=preentrenado, num_classes=n_clases)


def transformacion_entrenamiento():
    # Aumentos pensados para fototrampeo: encuadres distintos, espejo, cambios de luz y fotos
    # nocturnas en blanco y negro (las cámaras usan infrarrojo de noche).
    return T.Compose([
        T.RandomResizedCrop(ENTRADA, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        T.RandomGrayscale(p=0.15),
        T.ToTensor(),
        T.Normalize(MEDIA, DESVIO),
    ])


def transformacion_evaluacion():
    return T.Compose([T.Resize((ENTRADA, ENTRADA)), T.ToTensor(), T.Normalize(MEDIA, DESVIO)])


def guardar(ruta, modelo, arquitectura, clases, extra=None):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'arquitectura': arquitectura, 'clases': list(clases), 'entrada': ENTRADA,
                'pesos': modelo.state_dict(), **(extra or {})}, ruta)


class Clasificador:
    """Carga un modelo entrenado y clasifica recortes (imágenes PIL)."""

    def __init__(self, ruta, dispositivo=None):
        datos = torch.load(ruta, map_location='cpu', weights_only=True)
        self.clases = datos['clases']
        self.arquitectura = datos['arquitectura']
        self.modelo = crear(self.arquitectura, len(self.clases), preentrenado=False)
        self.modelo.load_state_dict(datos['pesos'])
        self.dispositivo = dispositivo or ('cuda' if torch.cuda.device_count() else 'cpu')
        self.modelo.to(self.dispositivo).eval()
        self.transformar = transformacion_evaluacion()

    @torch.inference_mode()
    def probabilidades(self, recortes):
        """Devuelve una lista con un diccionario {clase: probabilidad} por recorte."""
        if not recortes:
            return []
        lote = torch.stack([self.transformar(r.convert('RGB')) for r in recortes]).to(self.dispositivo)
        p = self.modelo(lote).float().softmax(dim=1).cpu()
        return [dict(zip(self.clases, fila.tolist(), strict=True)) for fila in p]

    def predecir(self, recorte: Image.Image):
        return self.probabilidades([recorte])[0]
