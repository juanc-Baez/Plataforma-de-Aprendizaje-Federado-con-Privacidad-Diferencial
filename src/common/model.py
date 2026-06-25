"""
Unico punto de construccion del modelo ResNet-18 para el proyecto.

NUNCA instanciar ResNet fuera de build_model(). El cliente federado, el baseline
centralizado y los tests importan esta funcion. Asi es imposible construir por
accidente un modelo sin los tres fixes obligatorios para Opacus.

Los tres fixes obligatorios para Opacus:
  1. BatchNorm -> GroupNorm (ModuleValidator.fix): BatchNorm mezcla muestras,
     rompiendo la garantia de privacidad diferencial por-muestra.
  2. ReLU no-inplace: Opacus engancha hooks en el backward; las ops inplace
     pisan los tensores que esos hooks necesitan.
  3. Suma residual no-inplace (out = out + identity, NO out += identity):
     mismo motivo que ReLU, en el forward de cada BasicBlock.

NOTA: si en el futuro se migra a ResNet-50, sus bloques Bottleneck tambien tienen
out += identity -> hay que parchar Bottleneck.forward de la misma forma.
"""
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from torchvision.models.resnet import BasicBlock
from opacus.validators import ModuleValidator


def _basic_block_forward(self, x):
    identity = x
    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)
    out = self.conv2(out)
    out = self.bn2(out)
    if self.downsample is not None:
        identity = self.downsample(x)
    out = out + identity  # fix 3: NO usar out += identity (inplace)
    out = self.relu(out)
    return out


def build_model(num_classes: int = 14, pretrained: bool = True) -> nn.Module:
    """Construye ResNet-18 adaptado para rayos X multi-label, compatible con Opacus.

    Cambios respecto al ResNet-18 original de torchvision:
    - conv1: 3 canales -> 1 canal (rayos X en escala de grises)
    - fc: 1000 clases -> num_classes (default 14 patologias NIH)
    - BatchNorm -> GroupNorm (fix 1)
    - ReLU inplace -> False (fix 2)
    - BasicBlock.forward sin += (fix 3)

    pretrained=True: inicializa con pesos ImageNet (palanca grande de AUC y clave
    para que el modelo-DP no colapse). Los pesos preentrenados de conv1 (3 canales)
    se promedian a 1 canal (el gris ~ promedio RGB). Los pesos del CONV sobreviven a
    ModuleValidator.fix (que solo cambia las capas de norma BN->GN); las GroupNorm
    arrancan en (1,0) y se afinan en el entrenamiento. En contenedor, los pesos
    vienen pre-cacheados en la imagen (Dockerfile.client); no hay descarga en runtime.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if pretrained:
        # conv1 RGB->gris: promediar los pesos preentrenados sobre el eje de canales.
        w_gray = model.conv1.weight.data.mean(dim=1, keepdim=True)  # [64,3,7,7] -> [64,1,7,7]
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.conv1.weight.data = w_gray
    else:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    model = ModuleValidator.fix(model)        # fix 1: BatchNorm -> GroupNorm

    for m in model.modules():                 # fix 2: ReLU no-inplace
        if isinstance(m, nn.ReLU):
            m.inplace = False

    BasicBlock.forward = _basic_block_forward  # fix 3: suma residual no-inplace

    return model
