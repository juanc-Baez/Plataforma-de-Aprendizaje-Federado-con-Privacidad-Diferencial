"""
Test del modelo: build_model() debe producir un ResNet-18 COMPATIBLE con Opacus
(0 incompatibilidades de ModuleValidator), que es la garantía de los tres fixes
obligatorios (BatchNorm→GroupNorm, ReLU no-inplace, suma residual no-inplace).

Se usa pretrained=False para no depender de la descarga de pesos ImageNet.
"""
import torch

from src.common.model import build_model


def test_build_model_es_opacus_compatible():
    from opacus.validators import ModuleValidator
    model = build_model(num_classes=14, pretrained=False)
    errores = ModuleValidator.validate(model, strict=False)
    assert errores == [], f"El modelo no es Opacus-compatible: {errores}"


def test_build_model_entrada_1_canal_salida_14():
    model = build_model(num_classes=14, pretrained=False)
    x = torch.randn(2, 1, 224, 224)   # batch de 2 rayos X en escala de grises
    y = model(x)
    assert y.shape == (2, 14)


def test_build_model_sin_batchnorm():
    """Ninguna capa BatchNorm debe sobrevivir (rompería la garantía DP por-muestra)."""
    import torch.nn as nn
    model = build_model(num_classes=14, pretrained=False)
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
                   for m in model.modules())
