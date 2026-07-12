import torch
import torchvision.models as models
from torchvision.models.resnet import BasicBlock
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.utils.batch_memory_manager import BatchMemoryManager
from torch.utils.data import DataLoader, TensorDataset

print("torch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ResNet-18: 1 canal de entrada (rayos X en gris) y 14 salidas (multi-label)
model = models.resnet18(weights=None)
model.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = torch.nn.Linear(model.fc.in_features, 14)

# BatchNorm -> GroupNorm (Opacus rechaza BatchNorm)
print("Incompatibilidades sin corregir:", len(ModuleValidator.validate(model, strict=False)))
model = ModuleValidator.fix(model)
print("Incompatibilidades tras ModuleValidator.fix():", len(ModuleValidator.validate(model, strict=False)))

# Opacus calcula gradientes por-muestra con hooks en el backward, y CUALQUIER
# operacion inplace los rompe. ResNet tiene dos focos de inplace:
#  1) los ReLU (inplace=True por defecto)
#  2) la suma residual de cada bloque, escrita como `out += identity`
# (1) Desactivar inplace en todos los ReLU:
for module in model.modules():
    if isinstance(module, torch.nn.ReLU):
        module.inplace = False


# (2) Reescribir el forward del bloque residual usando `out = out + identity`
# (crea un tensor nuevo) en vez de `out += identity` (modifica en su lugar):
def _basic_block_forward(self, x):
    identity = x
    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)
    out = self.conv2(out)
    out = self.bn2(out)
    if self.downsample is not None:
        identity = self.downsample(x)
    out = out + identity  # no usar out += identity: la suma inplace rompe los hooks de Opacus
    out = self.relu(out)
    return out


BasicBlock.forward = _basic_block_forward

model = model.to(device)

# Datos de juguete: 64 imagenes 1x224x224
x = torch.randn(64, 1, 224, 224)
y = torch.randint(0, 2, (64, 14)).float()
loader = DataLoader(TensorDataset(x, y), batch_size=16)

optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
criterion = torch.nn.BCEWithLogitsLoss()

# epsilon objetivo = 10 -> Opacus calcula el ruido necesario
privacy_engine = PrivacyEngine()
model, optimizer, loader = privacy_engine.make_private_with_epsilon(
    module=model, optimizer=optimizer, data_loader=loader,
    epochs=1, target_epsilon=10.0, target_delta=1e-5, max_grad_norm=1.0,
)

model.train()
# lote logico 16, lote fisico 8 -> asi cabe en 8GB sin romper el accounting
with BatchMemoryManager(data_loader=loader, max_physical_batch_size=8,
                        optimizer=optimizer) as safe_loader:
    for xb, yb in safe_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

print(f"OK -- paso DP completo. epsilon tras 1 epoch ~ {privacy_engine.get_epsilon(delta=1e-5):.2f}")
