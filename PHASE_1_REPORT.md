# AegisCR — Relatório Técnico da Fase 1: Fundação e Arquitetura

> **Fase**: Fase 1 — Fundação e Arquitetura  
> **Status**: Concluído e Validado  
> **Data**: 27 de Novembro de 2026  
> **Diretório Raiz**: `c:\Users\Renan\IA-Clash\aegiscr\`

---

## 1. Escopo e Objetivos da Fase 1

O objetivo da Fase 1 foi estabelecer a espinha dorsal técnica do **AegisCR** como uma base de código autônoma, modular, tipada e orientada a contratos, garantindo:
1. Desacoplamento total de implementações legadas de referência.
2. Imposição estrita de conformidade legal e regras da plataforma (sem injeção, sem hooks, sem leitura de memória).
3. Contratos de dados imutáveis e versionados (`v1.0.0`) para eliminação de desvios (*schema drift*).
4. Infraestrutura de logging e métricas preparada para monitoramento de latência em milissegundos.
5. Suíte de testes automatizados executada no ambiente local com 100% de aprovação.

---

## 2. Componentes Implementados

### 2.1 Configuração Centralizada e Segurança (`aegiscr/config.py`)
- **Perfis de Ambiente**: Suporte nativo a perfis declarativos:
  - `local_rx580`: Otimizado para inferência local com ONNX Runtime DirectML e CPU HUD.
  - `cloud_cuda`: Configurado para treinamento em larga escala com PyTorch e aceleração CUDA.
  - `sim_only`: Configuração mínima para testes e simulações determinísticas.
- **`TargetGuard` (Compliance Enforcement)**:
  - Implementa um mecanismo *fail-closed* que proíbe terminantemente qualquer tentativa de leitura de memória de processo (`allow_memory_reading`), injeção de DLL/so (`allow_process_injection`) ou interceptação via Frida (`allow_frida_hooking`).
  - Qualquer ativação dessas flags dispara imediatamente uma `ComplianceViolationError`.

### 2.2 Hierarquia Padronizada de Exceções (`aegiscr/exceptions.py`)
- Define uma árvore de exceções fortemente tipada derivada de `AegisError`:
  - `ConfigurationError`: Falhas em parâmetros de inicialização.
  - `ContractViolationError`: Violações de formato, tipos ou limites geométricos.
  - `ComplianceViolationError`: Violações de conformidade de segurança.
  - `CaptureError` / `FrameTimeoutError`: Falhas no pipeline de vídeo.
  - `StateError` / `ActionLedgerError`: Erros de transição de estado e gasto de elixir.
  - `SimError` / `SimFidelityError`: Divergências do ambiente simulado.

### 2.3 Logging Estruturado (`aegiscr/logging.py`)
- `JsonFormatter`: Formatação padronizada em JSONL de linha única, incluindo timestamp Unix, timestamp monotônico em nanossegundos (`monotonic_ns`), nível de log, nome do componente e campos extras de telemetria.
- Preparado para análise assíncrona e ingestão em data lakes locais ou monitoramento em tempo real.

### 2.4 Primitivas e Catálogo Canônico (`aegiscr/contracts/primitives.py`)
- `CanonicalCardID`: Registro canônico de identificadores de cartas unificando variações de nomenclatura encontradas nas referências (ex.: `HogRider`, `IceGolemite`, `Musketeer`, `Log`, `Cannon`, etc.).
- Inclui tokens sentinela obrigatórios:
  - `UNKNOWN = "unknown"`: Para entidades com detecção inconclusiva (evitando classificar arbitrariamente unidades incertas como `Knight`).
  - `EMPTY = "empty"`: Para slots de mão vazios durante animações de ciclo.
- Enums tipados: `Team` (`ALLY=0`, `ENEMY=1`, `NEUTRAL=2`), `CardSlot` (`SLOT_0` a `SLOT_3`, `NEXT_SLOT`), `ActionStatus`, `ScreenState`, `TowerSlot`, `EntityKind`, `MatchPhase`.

### 2.5 Geometria da Arena e `BoardWarp` (`aegiscr/contracts/geometry.py`)
- **Espaço Canônico**:
  - Malha contínua de 18×32 tiles (`ARENA_WIDTH_TILES = 18`, `ARENA_HEIGHT_TILES = 32`).
  - Resolução em meio-tiles (36×64) e subtiles (18.000 subtiles por tile, compatível com o RoyaleSim).
  - Linha do rio demarcada em `y = 16.0`, pontes esquerda (`x = 3.5`) e direita (`x = 14.5`).
- **`BoardWarp`**:
  - Implementa transformação perspectiva bilinear e sua bijeção analítica reversa.
  - Converte coordenadas de tiles para pixels de tela (720×1280) e vice-versa.
  - Erro numérico de reversibilidade medido em testes: `< 0.05` tiles em toda a área jogável.

### 2.6 Schemas Canônicos e Interfaces (`aegiscr/contracts/schemas.py`, `interfaces.py`)
- `FrameMetadata` e `RawFrame`: Carregam imagem em buffer contíguo (`np.ndarray`) com monitoramento de idade em milissegundos (`age_ms`).
- `EntityState`, `TowerState`, `HandCard`, `ActionCommand`, `PendingAction`, `BeliefState`.
- `MatchState` (Schema `v1.0.0`): Modelo canônico unificado entre visão ao vivo e simulador.
- Protocolos abstratos `FrameSource`, `StateObserver`, `ActionDispatcher`, `SimEnvironment` garantem isolamento modular sem acoplamento de classes concretas.

---

## 3. Evidências de Teste e Validação

A suíte `tests/test_phase1_foundation.py` foi executada com o interpretador Python 3.12, cobrindo:
1. `test_default_config_valid`: Validação dos valores padrão de configuração.
2. `test_target_guard_blocks_unauthorized_features`: Bloqueio de memória e Frida com emissão de `ComplianceViolationError`.
3. `test_invalid_capture_config`: Rejeição de dimensões negativas ou FPS inválido.
4. `test_invalid_state_config`: Rejeição de timeouts de ação incoerentes.
5. `test_json_formatter_output`: Validação de saída JSON estruturada com campos monotônicos.
6. `test_canonical_card_id_parsing`: Resolução de nomes e fallback seguro para `UNKNOWN`.
7. `test_tile_point_geometry`: Conversões para subtiles, half-tiles e limites de território aliado.
8. `test_board_warp_bijections`: Teste de reversibilidade de coordenadas (tile -> pixel -> tile).
9. `test_match_state_schema_defaults`: Integridade do schema `MatchState` v1.0.0.

**Resultado da Fase 1**: **9 testes executados / 9 aprovados (100% de sucesso)**.
