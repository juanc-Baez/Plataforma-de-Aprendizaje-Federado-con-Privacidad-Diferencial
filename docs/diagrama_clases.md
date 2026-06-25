# Diagrama de clases — prototipo completo

> Totalidad de las clases del prototipo de Aprendizaje Federado con Privacidad
> Diferencial. Incluye las clases ya codificadas y las del cliente con DP
> (`LocalTrainer`, `PrivacyAccountant`), parte del diseño del prototipo.
> **No incluye** tablas SQLite (`experiments`, `nodes`, `rounds`,
> `node_round_metrics`, `model_evaluations`) → ésas van en el **diagrama
> entidad-relación** (Anexo A). Tampoco incluye funciones de módulo
> (`build_model`, `multilabel_report`, `set_seeds`): no son clases.

```mermaid
classDiagram
    %% Bases externas (framework / builtin) - solo para mostrar herencia real
    class FedAvg {
        <<externo Flower>>
    }
    class NumPyClient {
        <<externo Flower>>
    }
    class Dataset {
        <<externo torch>>
    }
    class Exception {
        <<externo builtin>>
    }

    %% ====== Clases del prototipo ======
    class Aggregator {
        <<orquestador FL>>
        -MetricsRepository repo
        -NodeRegistry registry
        -String run_id
        -Parameters latest_parameters
        +aggregate_fit(round, results, failures) Parameters
        +aggregate_evaluate(round, results, failures)
    }
    class FederatedClient {
        <<nodo FL>>
        -String node_id
        -LocalTrainer trainer
        -Device device
        +get_parameters(config) List
        +fit(parameters, config) Tuple
        +evaluate(parameters, config) Tuple
    }
    class LocalTrainer {
        <<entrenamiento DP>>
        -Module modelo
        -DataLoader datos
        -PrivacyAccountant accountant
        -Float noise_multiplier
        -Float max_grad_norm
        +entrenar_con_dp() Float
        +obtener_parametros() List
    }
    class PrivacyAccountant {
        <<privacidad>>
        -Float epsilon_objetivo
        -Float epsilon_acumulado
        -Float delta
        +consumir(eps_paso)
        +chequear_presupuesto() Boolean
        +obtener_consumo() Float
    }
    class NodeRegistry {
        <<gobernanza>>
        -MetricsRepository repo
        +registrar_nodo(node_id, cert_path) String
        +ensure_registered(node_id, fingerprint)
        +seed_from_certs(certs_dir) int
    }
    class MetricsRepository {
        <<persistencia>>
        +guardar_experimento(...) String
        +iniciar(run_id)
        +finalizar(run_id)
        +detener(run_id, motivo)
        +registrar_nodo(node_id, fp) String
        +guardar_ronda(run_id, n, ...)
        +marcar_ronda_fallida(run_id, n)
        +guardar_evaluacion(...)
        +obtener_rondas(run_id) List
        +obtener_metricas_nodo(run_id) List
        +exportar_historial(run_id) Archivo
    }
    class ModelEvaluator {
        <<evaluacion>>
        -MetricsRepository repo
        -Module model
        -DataLoader test_loader
        -Device device
        +evaluar_sobre_test() Dict
        +exportar_pesos(path) int
        +persistir(run_id, rep, ...)
    }
    class ChestXrayDataset {
        <<datos>>
        -List filenames
        -Dict labels
        +__len__() int
        +__getitem__(idx) Tuple
    }
    class NodeAlreadyExists {
        <<excepcion>>
    }

    %% Herencia real
    Aggregator --|> FedAvg
    FederatedClient --|> NumPyClient
    ChestXrayDataset --|> Dataset
    NodeAlreadyExists --|> Exception

    %% Composicion del cliente con privacidad diferencial
    FederatedClient *-- LocalTrainer : compone
    LocalTrainer *-- PrivacyAccountant : usa

    %% Dependencias (imports / uso en el codigo)
    Aggregator ..> MetricsRepository : persiste
    Aggregator ..> NodeRegistry : siembra
    NodeRegistry ..> MetricsRepository : delega
    NodeRegistry ..> NodeAlreadyExists : maneja
    MetricsRepository ..> NodeAlreadyExists : lanza
    ModelEvaluator ..> MetricsRepository : persiste
    FederatedClient ..> ChestXrayDataset : carga
    LocalTrainer ..> ChestXrayDataset : entrena
    ModelEvaluator ..> ChestXrayDataset : evalua
```

## Trazabilidad: cada clase del diagrama a su lugar en el código

| Clase | Archivo | Estado | Responsabilidad |
|---|---|---|---|
| `Aggregator` | `src/server/server.py:66` | implementada | Estrategia FedAvg; agrega pesos y persiste cada ronda. Hereda de Flower `FedAvg`. |
| `FederatedClient` | `src/client/client.py:71` | implementada | Nodo federado; entrena local y dialoga con el agregador. Hereda de Flower `NumPyClient`. |
| `NodeRegistry` | `src/server/node_registry.py:25` | implementada | Padrón del consorcio (huella X.509). La validación mTLS la termina nginx, no esta clase. |
| `MetricsRepository` | `src/common/db.py:450` | implementada | Fachada de persistencia (SQLite). Único punto de escritura de métricas. |
| `ModelEvaluator` | `src/server/evaluator.py:67` | implementada | Evalúa el modelo final sobre el test global (AUC por patología, etc.). |
| `ChestXrayDataset` | `src/common/dataset.py:38` | implementada | Dataset multi-label NIH ChestX-ray14. Hereda de torch `Dataset`. |
| `NodeAlreadyExists` | `src/common/db.py:293` | implementada | Excepción de dominio: alta de nodo duplicado. |
| `LocalTrainer` | `src/client/` (diseño DP) | por implementar | Encapsula DP-SGD (Opacus): `BatchMemoryManager`, ruido, clipping. Lo compone `FederatedClient`. |
| `PrivacyAccountant` | `src/client/` (diseño DP) | por implementar | Contabilidad del presupuesto ε (`target_epsilon ≤ 10`). Lo usa `LocalTrainer`. |

`FedAvg`, `NumPyClient`, `Dataset` y `Exception` son clases **externas** (Flower / PyTorch /
builtin); aparecen sólo para mostrar la herencia real, no son parte del prototipo.

## Lo que NO está en este diagrama (a propósito)

- **Tablas SQLite** (`experiments`, `nodes`, `rounds`, `node_round_metrics`,
  `model_evaluations`): son datos, no clases → **diagrama entidad-relación** (Anexo A).
  Su comportamiento (ciclo de vida del experimento, registro de métricas) vive en
  `MetricsRepository` / `db.py`.
- **Funciones de módulo**, no clases: `build_model()` (`model.py`),
  `multilabel_report()` (`metrics.py`), `set_seeds()` / `seed_worker()` (`seed.py`),
  `weighted_average()` (`server.py`).
