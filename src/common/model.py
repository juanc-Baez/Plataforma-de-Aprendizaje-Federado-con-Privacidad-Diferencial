"""
Construcción del ResNet-18. Todo el proyecto crea el modelo con build_model().

Opacus necesita tres cambios sobre el ResNet de torchvision:
  1. GroupNorm en lugar de BatchNorm, que mezcla muestras del lote y rompe la
     garantía por muestra.
  2. ReLU sin inplace, porque pisa tensores que usan los hooks de Opacus.
  3. La suma residual como out = out + identity, por lo mismo.

Si algún día se pasa a ResNet-50, Bottleneck.forward necesita el mismo arreglo.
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
    out = out + identity  # cambio 3: no usar out += identity
    out = self.relu(out)
    return out


def build_model(num_classes: int = 14, pretrained: bool = True) -> nn.Module:
    """ResNet-18 para radiografías: entrada de 1 canal, num_classes salidas
    multi-label y los tres cambios para Opacus.

    Con pretrained=True parte de los pesos de ImageNet; los de conv1 se promedian
    sobre los 3 canales para pasar a escala de grises. ModuleValidator.fix solo
    reemplaza las capas de normalización, así que las convoluciones conservan los
    pesos preentrenados. En Docker los pesos ya están en la imagen del nodo.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if pretrained:
        # conv1 de RGB a gris: promedio de los pesos sobre los canales.
        w_gray = model.conv1.weight.data.mean(dim=1, keepdim=True)  # [64,3,7,7] -> [64,1,7,7]
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.conv1.weight.data = w_gray
    else:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    model = ModuleValidator.fix(model)        # cambio 1: BatchNorm -> GroupNorm

    for m in model.modules():                 # cambio 2: ReLU sin inplace
        if isinstance(m, nn.ReLU):
            m.inplace = False

    BasicBlock.forward = _basic_block_forward  # cambio 3: suma residual sin inplace

    return model
