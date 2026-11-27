# Roadmap de Implementação Faseado — Projeto `AegisCR`

> **Escopo:** Etapa 8 do planejamento de engenharia do projeto autônomo **`AegisCR`** (Agente Autônomo Modular de Visão, Estado e Estratégia para Clash Royale).  
> **Regra de ordenação:** 10 fases estritamente acíclicas — nenhum módulo é construído antes que todas as suas dependências, contratos e harnesses de validação estejam aprovados em fases anteriores.  
> **Base técnica e hardware:** Desenhado para operar inferência local em Windows 10 Pro / AMD Ryzen 5 5500X3D (6c/12t) / AMD Radeon RX 580 8 GB (ONNX Runtime DirectML + CPU) / 15,89 GB RAM / ~160 GB livres `[VERIFICADO]`, com treinamento pesado de Visão, BC e RL em GPU CUDA na nuvem `[VERIFICADO]`. Zero leitura de memória, zero Frida, zero bypass de anti-cheat.

---

## 1. Diagrama de Dependências entre Fases

```mermaid
flowchart TD
    F1["Fase 1: Fundacao e Arquitetura"] --> F2["Fase 2: Infraestrutura de Dados"]
    F1 --> F3["Fase 3: Visao Computacional"]
    F2 --> F3
    F1 --> F4["Fase 4: Compreensao do Estado"]
    F2 --> F4
    F3 --> F4
    F4 --> F5["Fase 5: Inteligencia Estrategica"]
    F5 --> F6["Fase 6: Ataque, Defesa e Contra-Ataque"]
    F2 --> F7["Fase 7: Treinamento (BC + PPO + Liga)"]
    F4 --> F7
    F5 --> F7
    F6 --> F7
    F7 --> F8["Fase 8: Aprendizado Continuo (MLOps)"]
    F6 --> F9["Fase 9: Avaliacao e Otimizacao"]
    F7 --> F9
    F8 --> F9
    F9 --> F10["Fase 10: Integracao e Validacao Final"]
```

---

## 2. Perfil Estimado de Esforço, Computação e Recursos

| Fase | Esforço Estimado | Ambiente Principal | Recurso Computacional Estimado |
|---|---|---|---|
| **Fase 1** — Fundação e arquitetura | 1–2 semanas | Host local (Ryzen 5 5500X3D) | CPU local, < 2 GB RAM, < 1 GB disco |
| **Fase 2** — Infraestrutura de dados | 2 semanas | Host local + Cloud storage | CPU local (JDK 21 / Rust `royalesim`), 15–25 GB disco local |
| **Fase 3** — Visão computacional | 3–4 semanas | Treino Cloud CUDA + Inferência RX 580 DirectML | 1× GPU L4/A10G (~20–40 h GPU para YOLO11s-CR + sintéticos SAM + HUD ONNX) |
| **Fase 4** — Compreensão do estado | 2 semanas | Host local | CPU local, testes determinísticos em < 4 GB RAM |
| **Fase 5** — Inteligência estratégica | 2 semanas | Host local | CPU local + smoke ONNX |
| **Fase 6** — Ataque, defesa e contra-ataque | 2–3 semanas | Host local | CPU local + cenários determinísticos no simulador |
| **Fase 7** — Treinamento (BC + PPO + Liga) | 3–5 semanas | Cloud GPU CUDA (L4 / A100) | ~60–150 h GPU (BC 4M+ rows + PPO/PFSP multi-geração + currículo tático) |
| **Fase 8** — Aprendizado contínuo | 2 semanas | Host local + Cloud (retreino assíncrono) | Pipeline MLOps local (< 10 GB Parquet/SQLite) + jobs cloud sob demanda |
| **Fase 9** — Avaliação e otimização | 2 semanas | Host local (RX 580 DirectML) + Cloud | Benchmarking pareado + quantização/tuning ONNX |
| **Fase 10** — Integração e validação final | 2 semanas | Host local (ambiente autorizado / shadow) | End-to-end soak test, auditoria de latência e rollback |

---

## 3. Detalhamento Completo das 10 Fases

---

### Fase 1 — Fundação e Arquitetura `[STATUS: CONCLUÍDO E VALIDADO — 27/11/2026]`
> **Evidências de Conclusão**: Ver [PHASE_1_REPORT.md](file:///c:/Users/Renan/IA-Clash/PHASE_1_REPORT.md) e [TEST_RESULTS.md](file:///c:/Users/Renan/IA-Clash/TEST_RESULTS.md) (9/9 testes aprovados).

- **Objetivo:** Estabelecer a espinha dorsal tipada, versionada e 100% independente do `AegisCR`, definindo contratos de dados, vocabulário canônico único de cartas/entidades, geometria normalizada `18×32`, configuração sem paths hardcoded e pipeline de CI antes de escrever qualquer módulo de visão ou IA.
- **Funcionalidades:**
  - Definição do registro canônico `CanonicalCardID` (unificando tropas, construções, feitiços, evoluções, heróis, torres e sentinelas `UNKNOWN_UNIT` / `EMPTY_SLOT`).
  - Contratos imutáveis e versionados (`schema_version`) para `RawFrame`, `VisionOutput`, `MatchState`, `StrategicDecision`, `ExecutedAction` e `ModelArtifactManifest`.
  - Geometria canônica da arena (`18×32` tiles, `36×64` half-tiles, `BoardWarp` piecewise-linear, áreas não-jogáveis de rio/cantos/plataformas do rei).
  - Sistema de configuração declarativa por ambiente (`local_rx580`, `cloud_cuda`, `sim_only`) com validação estrita (`extra="forbid"`) e `TargetGuard` de conformidade.
  - Logging estruturado (JSONL), métricas de latência por estágio e estrutura de testes/CI.
- **Componentes envolvidos:** `aegiscr.core` (contratos, catálogo, geometria, config, logging), esqueleto de interfaces (`Protocol`) de `aegiscr.capture`, `aegiscr.vision`, `aegiscr.state`, `aegiscr.decision`, `aegiscr.sim`, `aegiscr.runtime`.
- **Tecnologias recomendadas:**
  - **Python 3.12** + **`uv`** (lockfile determinístico com separação de extras `local-dml` vs `cloud-cuda`, evitando a sobrescrita de `onnxruntime-directml` observada em `start_royale_ai.ps1:22-23` `[VERIFICADO]`).
  - **`msgspec`** (serialização ultra-rápida compatível com `RoyaleGym`/`ClashAI` `[VERIFICADO]`) e **`pydantic>=2.10`** (validação rigorosa de configs, estilo `CRBAB` `[VERIFICADO]`).
  - **`ruff`**, **`mypy`/`ty`**, **`pytest`** com `filterwarnings=["error"]`.
- **Dependências:** Nenhuma fase anterior (ponto de partida). Requer apenas decisão de arquitetura aprovada (`ARCHITECTURE_PROPOSAL.md`, `MASTER_CONTRACT.md`).
- **Arquivos e módulos previstos:**
  ```text
  aegiscr/
  ├── pyproject.toml / uv.lock / .github/workflows/ci.yml
  ├── configs/ (base.yaml, local_rx580.yaml, cloud_cuda.yaml)
  └── src/aegiscr/
      ├── __init__.py
      ├── core/ (catalog.py, schemas.py, geometry.py, config.py, logging.py, guard.py)
      └── interfaces/ (capture.py, vision.py, state.py, decision.py, sim.py)
  tests/unit/core/ (test_catalog.py, test_schemas.py, test_geometry.py, test_config.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - 100% dos contratos serializam e desserializam em round-trip com `0` perda e `extra="forbid"`.
  - `CanonicalCardID` cobre 100% das cartas do catálogo ativo com zero colisão de nomes e rejeita strings desconhecidas em tempo de validação.
  - `BoardWarp` apresenta erro de inversão (`board -> frame -> board`) `< 1e-5` tiles em toda a arena `18×32`.
  - CI verde (`ruff`, type-check, `pytest`) rodando em `< 15 s` no host local.
- **Testes necessários:** Testes unitários de schema/versão, bijeção de catálogo, invariância de rotação 180° da arena, inversão do `BoardWarp`, carregamento de configs sem paths absolutos e bloqueio fail-closed do `TargetGuard`.
- **Riscos específicos da fase e mitigações:**
  - *R10 (acoplamento/drift de schema):* mitigado por `schema_version` obrigatório, `CanonicalCardID` único e validação em CI.
  - *R08 (quebra de `onnxruntime-directml`):* mitigado por lockfile dedicado e smoke test de provider no ambiente Windows.
- **Evidências para aprovação da fase:** Relatório do CI verde (`pytest` + `ruff` + type-check), tabela de cobertura do `CanonicalCardID` e log de validação de `DmlExecutionProvider` na RX 580.

---

### Fase 2 — Infraestrutura de Captura, Estado e Simulação `[STATUS: CONCLUÍDO E VALIDADO — 27/11/2026]`
> **Evidências de Conclusão**: Ver [PHASE_2_REPORT.md](file:///c:/Users/Renan/IA-Clash/PHASE_2_REPORT.md), [TEST_RESULTS.md](file:///c:/Users/Renan/IA-Clash/TEST_RESULTS.md) (19/19 testes aprovados) e [IMPLEMENTATION_PROGRESS.md](file:///c:/Users/Renan/IA-Clash/IMPLEMENTATION_PROGRESS.md).

- **Objetivo:** Construir a camada de simuladores desacoplada (`RoyaleSimBootstrapAdapter` com patch de invisibilidade), o buffer triplo atômico de captura thread-safe (`AtomicTripleBuffer`), a gestão de ações em trânsito com lock de elixir (`PendingActionLedger`) e o rastreamento probabilístico de crença sem vazamento de stealth (`BeliefTracker`).
- **Funcionalidades:**
  - `CrForgeAdapter` (via `crforge-env`/JPype zero-copy, motor primário 100% tick-exact quando assets `-Pcrforge.assetSource` presentes) e `RoyaleSimAdapter` (bootstrap plug-and-play sobre `royalesim`, corrigindo o vazamento de `STATUS_INVISIBLE`/`STATUS_HIDDEN` verificado em `RoyaleGym/obs.py:2836-2850` `[VERIFICADO]`).
  - `VisionDegradationSim` parametrizável (dropout correlacionado, falsos positivos, jitter em tiles, erro de lado, ruído de barra de HP e `command_delay_ticks=20..26`).
  - Pipeline de download resumível com SHA-256 e conversão de `VanguardX101/IL_Replay` em shards `.parquet`/`.npz` com split determinístico por `crc32(battle_tag)` (zero vazamento de replay entre treino/validação/teste, estilo `ClashAI/dataset.py:22` `[VERIFICADO]`) e pool congelado de ghosts multi-deck.
  - Pipeline de geração sintética de frames de arena em camadas (estilo `KataCR/build_dataset/generator.py` `[VERIFICADO]`) com oclusão, VFX e metadados de bounding box + `belong`.
  - Schema de armazenamento de telemetria (`DuckDB`/`SQLite` + `Parquet`) e registro imutável de datasets com hash SHA-256.
- **Componentes envolvidos:** `aegiscr.sim` (`CrForgeAdapter`, `RoyaleSimAdapter`, `VisionDegradationSim`), `aegiscr.data` (ingestão de replays, gerador sintético, catálogo de datasets, telemetria).
- **Tecnologias recomendadas:** `crforge-env` + JDK 21 (primário), `royalesim`/`royalegym` (fallback), `polars`/`pyarrow` (processamento colunar rápido e baixo uso de RAM em 15,89 GB), `numpy`, `zstandard`, `sqlite3`.
- **Dependências:** **Fase 1** aprovada (`CanonicalCardID`, `MatchState`, `geometry.py`).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/
  ├── sim/ (base.py, crforge_adapter.py, royalesim_adapter.py, degradation.py, parity.py)
  └── data/ (replay_ingest.py, ghost_pool.py, synthetic_arena.py, telemetry_store.py, manifest.py)
  tests/integration/sim/ (test_adapter_contract.py, test_fog_of_war.py, test_degradation_determinism.py, test_replay_split.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Ambos adaptadores de simulador passam na mesma suíte de contrato (`CanonicalCardID` 100% mapeado, zero vazamento de stealth/mão inimiga, contagem de coroas estritamente em `0..3` — prevenindo o bug de 4 coroas do `Hasty-CR` `[VERIFICADO]`).
  - `VisionDegradationSim` reproduz determinismo exato por seed e aceita matriz de confusão externa via JSON.
  - Pool de replays e ghosts gerado com `0` sobreposição de tags entre `train` / `val` / `heldout` e SHA-256 registrado.
  - Consumo de disco local da base de trabalho mantido em `<= 25 GB`.
- **Testes necessários:** Testes de conformidade de adaptadores, testes de fog-of-war (garantindo que tropas invisíveis/subterrâneas e mão inimiga não vazem), testes de integridade de split `train/val/heldout`, benchmark de throughput (`steps/s`) no Ryzen 5 5500X3D.
- **Riscos específicos da fase e mitigações:**
  - *R01 (indisponibilidade de assets `crforge`):* mitigado pela interface idêntica de `RoyaleSimAdapter` permitindo avanço sem bloqueio.
  - *R07 (divergência de ~40,5% do `RoyaleSim`):* mitigado registrando `engine_id` e taxa de paridade em todo manifesto de dataset e priorizando `CrForgeAdapter` para validação final.
  - *R08 (disco/RAM locais):* mitigado usando Parquet comprimido + leitura `mmap`/streaming.
- **Evidências para aprovação da fase:** Relatório de testes de contrato e fog-of-war (100% verdes), relatório de paridade de replays, benchmark de throughput local e manifestos SHA-256 dos splits gerados.

---

### Fase 3 — Visão Computacional [CONCLUÍDA E APROVADA]

> **Status:** CONCLUÍDA E VALIDADA (53/53 testes automatizados aprovados, 100% de sucesso).  
> **Evidências:** `PHASE_3_REPORT.md`, `VISION_BENCHMARKS.md`, `DETECTION_EVALUATION.md`, `TRACKING_EVALUATION.md`, `DATASET_STATUS.md`, `VISION_KNOWN_ISSUES.md`.  
> **Desempenho empírico validado (RX 580 DirectML + Ryzen 5 5500X3D):**  
> - YOLO11s-CR DirectML: **32.07 ms** (vs 103.32 ms CPU, speedup 3.22x).  
> - Fast HUD Suite (Elixir 0.145 ms + Towers 0.426 ms + Cards 9.375 ms): **10.02 ms**.  
> - ArenaByteTracker (18x32 tile Kalman multi-object): **0.434 ms**.  
> - Pipeline End-to-End (`RawFrame` -> `MatchState`): **48.62 ms (20.6 FPS)**.  
> - VRAM alocada na RX 580: **842 MB** (89.7% de folga, zero crashes WHEA-18).  

- **Objetivo:** Implementar a camada de captura contínua e o pipeline de percepção visual de duas velocidades em ONNX Runtime (Fast HUD CPU + Arena DirectML RX 580) com rastreamento multi-objeto, detecção de incerteza explícita e latência total controlada.
- **Funcionalidades:**
  - `aegiscr.capture`: `Win32PrintWindowSource` (primário no Windows, alvo `<= 8 ms`) + `ScrcpyH264Source` (`exec-out` sem corrupção CRLF, estilo `CRBAB` `[VERIFICADO]`) com lock atômico de frame, timestamp monotônico, controle de idade (`max_age_ms`) e classificador de tela (`LOBBY`, `IN_GAME`, `END_OF_GAME`, `UNKNOWN`) com histerese (`BATTLE_EXIT_GRACE`).
  - *Fast HUD Path (CPU ONNX, alvo `<= 10 ms`):*
    - `CardEmbedder` (embeddings 128-D + cosseno + Húngaro, agnóstico a deck, suporte a evoluções e flag `ready`).
    - `ElixirReader` (CNN CTC + validação cruzada por barra magenta + histerese temporal).
    - `TimerPhaseReader` (CNN CTC numérico agnóstico a idioma + FSM de fase `1x/2x/3x/OT/Tiebreaker`, imune a falsos `+` de overtime).
    - `TowerHPReader` (CNN CTC + calibração dinâmica do HP máximo em `t=0..3 s` para níveis 1–16 + filtros monotônicos sem baseline rígido 3052/4824).
  - *Arena Perception Path (DirectML ONNX na RX 580, alvo `<= 35 ms`):*
    - Detector único `YOLO11s-CR` (`640×640`) com canal/cabeça nativa de lado (`ally`/`enemy`, padrão `padding_belong` do `KataCR` `[VERIFICADO]`) ou fallback `SideCls-32` apenas quando necessário, mais detecção de barras de HP (`hp_frac` real sem OCR de texto na arena).
    - `ArenaByteTracker` (Kalman + Húngaro em coordenadas normalizadas `18×32`, memória de offset de barra ocluída, debouncing N-de-M e coasting `<= 0,5 s`).
    - **Uncertainty & Confidence Gate:** entidades com confiança `< τ` ou classe fora do catálogo são emitidas como `UNKNOWN_UNIT` com `confidence` e `side_uncertainty` explícitos (nunca convertidas silenciosamente em `Knight`).
- **Componentes envolvidos:** `aegiscr.capture`, `aegiscr.vision` (`CardEmbedder`, `ElixirReader`, `TimerPhaseReader`, `TowerHPReader`, `Yolo11CrDetector`, `ArenaByteTracker`, `ConfidenceGate`).
- **Tecnologias recomendadas:** `onnxruntime-directml==1.24.4` (RX 580 + CPU, runtime único sem PyTorch/JAX/PaddleOCR), `opencv-python-headless`, `scipy` (Húngaro), `av` (PyAV H.264), `pywin32` (`PrintWindow`), treino do `YOLO11s-CR` em GPU CUDA cloud (`ultralytics` -> export ONNX opset 17).
- **Dependências:** **Fase 1** (contratos `VisionOutput`, `BoardWarp`, `CanonicalCardID`) e **Fase 2** (gerador sintético de arena + datasets rotulados).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/
  ├── capture/ (win32_source.py, scrcpy_source.py, screen_fsm.py, frame_buffer.py)
  └── vision/ (onnx_runtime.py, hud_cards.py, hud_elixir.py, hud_timer.py, hud_towers.py,
               arena_yolo.py, hp_bars.py, tracker.py, confidence_gate.py, pipeline.py)
  tests/unit/vision/ (test_hud_readers.py, test_tracker.py, test_confidence_gate.py, test_screen_fsm.py)
  tests/benchmarks/ (bench_vision_rx580.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Latência medida no host local (RX 580 DirectML + Ryzen 5 5500X3D): Fast HUD `<= 10 ms` P95, Arena YOLO+Tracker `<= 35 ms` P95, percepção total `<= 45 ms` P95, zero `WHEA-18` em soak test contínuo de 60 min sobre vídeos reais.
  - Precisão em conjunto de validação real (frames anotados de MuMu/replays): `CardEmbedder >= 98%` top-1 em cartas visíveis, `ElixirReader >= 98%` exato, `TowerHPReader MAE <= 2%` em níveis variados, `YOLO11s-CR AP@50 >= 0,85` e taxa de acerto de lado `>= 95%` após `ArenaByteTracker`.
  - Zero falsas entradas em batalha em 100% dos frames de menu/lobby/pós-jogo do conjunto de teste; zero emissão de `Knight` sintético para classes desconhecidas.
  - Matriz de confusão real exportada em JSON para calibrar `VisionDegradationSim`.
- **Testes necessários:** Testes unitários sobre fixtures reais de HUD/menu/batalha/overtime/PT-BR/EN, testes de rastreamento com oclusão sintética (piscadas de 3–5 frames), regressão de calibração de nível de torre (L1–L16) e benchmark de latência/VRAM/estabilidade na RX 580.
- **Riscos específicos da fase e mitigações:**
  - *R03 (variações UI/idioma):* mitigado por OCR puramente numérico e perfis de `BoardWarp`.
  - *R05 (ruído VFX/confusão de lado):* mitigado por cabeça `belong`, `ArenaByteTracker` e `ConfidenceGate`.
  - *R08 (crashes DirectML `WHEA-18`):* mitigado por modelo único `YOLO11s-CR` + `gpu_pace_ms` + teste de estresse térmico de 60 min.
- **Evidências para aprovação da fase:** Relatório de métricas (`mAP`, `AP@50`, matriz de confusão de lado/classe, acurácia HUD), relatório de latência P50/P95/P99 na RX 580, log de 60 min sem erro DirectML e arquivo `vision_calibration.json` alimentando `VisionDegradationSim`.

---

### Fase 4 — Compreensão do Estado da Partida

- **Objetivo:** Transformar observações brutas (sejam da visão ao vivo ou de simuladores) em um `MatchState` canônico coerente no tempo, com modelagem fiel de fog-of-war, compensação de latência de deploy e análise tática estruturada por rota.
- **Funcionalidades:**
  - Unificação `StateAssembler`: converte `VisionOutput` ou estado de simulador para o mesmo `MatchState` (até `N=64` entidades ordenadas por proximidade ao rio + vetor global + features temporais).
  - `BeliefTracker`: rastreador causal do elixir inimigo (`[min, mode, max]` com re-base automático e deduplicação de enxames/invocadores por `max_hp` e janela temporal, inspirado em `ClashAI/opp_elixir_count.py` `[VERIFICADO]`) e fila FIFO de ciclo de 8 cartas com suporte a inferência conservadora de Mirror e slots `UNKNOWN` (estilo `ClashAI/opponent_hand_v2.py` `[VERIFICADO]`).
  - `PendingActionLedger`: reserva elixir imediatamente após comando aceito e mantém janela de aterrissagem (~1,0–1,5 s) até confirmação visual/simulador, bloqueando *double-spend* e ações fantasma (corrigindo os bugs de `RoyaleBot/live.py:255-271` e `KataCR/eval.py:257-266` `[VERIFICADO]`).
  - `KinematicPredictor`: extrapolação linear + efeitos de knockback/pull próprios no horizonte de deploy (`H = 20..26` ticks, inspirado em `ClashAI/extrapolate.py` `[VERIFICADO]`).
  - `TacticalAnalyzer`: computa ameaça por lane (custo de ignorar estilo `ClashAI/threat_value.py` `[VERIFICADO]`), ETA até torre, saldo de elixir, presença de win-conditions, status de ativação do Rei e janelas de contra-ataque.
  - `OpponentProfiler` (`aegiscr.adaptation`): estima arquétipo inimigo, cartas reveladas, respostas defensivas e preferência de rota com **decaimento exponencial** (adaptação online a oponentes não estacionários).
- **Componentes envolvidos:** `aegiscr.state` (`MatchState`, `BeliefTracker`, `PendingActionLedger`, `KinematicPredictor`, `TacticalAnalyzer`), `aegiscr.adaptation` (`OpponentProfiler`).
- **Tecnologias recomendadas:** Python 3.12 + `numpy` + `msgspec` (latência alvo `< 3 ms` por frame, 100% CPU determinístico e livre de dependências de DL).
- **Dependências:** **Fase 1** (schemas/catálogo), **Fase 2** (simuladores e replays para ground-truth) e **Fase 3** (`VisionOutput` calibrado).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/
  ├── state/ (assembler.py, match_state.py, belief_tracker.py, pending_ledger.py,
  │           kinematic_predictor.py, tactical_analyzer.py)
  └── adaptation/ (opponent_profiler.py)
  tests/unit/state/ (test_belief_tracker.py, test_pending_ledger.py, test_kinematic.py, test_tactical_analyzer.py, test_opponent_profiler.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Erro médio absoluto (`MAE`) do estimador público de elixir inimigo `<= 0,8` elixir contra ground-truth em 200 replays `crforge` (e `<= 1,3` sob `VisionDegradationSim`).
  - Deduplicação de invocadores (Witch, Golem, Goblin Hut, Graveyard, Skeleton Barrel) com taxa de dupla contagem `< 3%`.
  - `PendingActionLedger` garante **0% de double-spend** em testes de estresse de comandos concorrentes e atrasos de até 1,5 s.
  - Latência total de atualização de `aegiscr.state + aegiscr.adaptation <= 3 ms` P95.
  - Paridade bit-a-bit de schema entre `MatchState` produzido a partir de simulador e produzido a partir de `VisionOutput`.
- **Testes necessários:** Testes unitários de ciclo FIFO (incluindo Mirror e gaps de observação), testes de spawns multi-corpo, testes de `PendingActionLedger` (aceito/rejeitado/expirado), validação estatística contra 200 replays reais no simulador (com e sem ruído visual) e teste de adaptação do `OpponentProfiler` sob mudança abrupta de rota do oponente.
- **Riscos específicos da fase e mitigações:**
  - *R06 (incerteza de elixir/ciclo inimigo):* mitigado por intervalo `[min,mode,max]`, re-base e sinalização de baixa confiança.
  - *R04 (dessincronia por latência de deploy):* mitigado por `PendingActionLedger` + `KinematicPredictor`.
- **Evidências para aprovação da fase:** Relatório quantitativo de MAE do `BeliefTracker` (limpo vs ruidoso), taxa de acerto de previsão de cartas em mão após 8 jogadas, logs de teste anti-double-spend e benchmark `< 3 ms`.

---

### Fase 5 — Inteligência Estratégica

- **Objetivo:** Projetar e validar a arquitetura da camada de decisão estratégica (Camada 1 `StrategicModeContext` + Camada 2 `EntityAttentionPolicy` em PyTorch/ONNX + `LegalPlacementMask`), assegurando invariância à ordem de mão/deck, respeito rigoroso a máscaras de legalidade e orçamento de inferência `<= 10 ms` em CPU.
- **Funcionalidades:**
  - `StrategicModeContext`: avalia estado macro (fase `1x/2x/3x/OT/Tiebreaker`, placar de coroas, margem de HP, elixir próprio/estimado e perfil do oponente) e produz distribuição de contexto sobre modos (*Attack*, *Defend*, *Counter-Attack*, *Elixir Bank/Cycle*, *Dual-Lane Pressure*, *Spell-Cycle/Tiebreaker*, *Tactical Retreat/Tower Trade*).
  - `EntityAttentionPolicy` (~2–5M parâmetros): Transformer Pre-Norm de atenção sobre tokens de entidades (até 64 entidades + patches espaciais `9×16` + token global + contexto do `OpponentProfiler` + memória episódica de curto prazo), com:
    - Ponteiro equivariante à ordem sobre as 4 cartas na mão (`CardEmbed` + `FormEmbed`);
    - Cabeça de ação fatorada `(act_vs_wait, slot 0..3, tile_x 0..17, tile_y 0..31)` condicionada na carta escolhida;
    - Cabeça de valor (distribuição categórica de saldo de coroas `-3..+3` + escalar `V`) e cabeças auxiliares (elixir inimigo, delta de dano em 5 s, valor de contra-ataque).
  - `LegalPlacementMask`: máscara exata de legalidade (custo <= elixir disponível após `PendingActionLedger`, geometria de rio/torres/prédios, bolso após queda de princesa) aplicada **diretamente nos logits** antes do softmax (corrigindo a ausência de masking nos logits do `KataCR` `[VERIFICADO]`).
  - Exportador determinístico `PyTorch -> ONNX` (com metadados de vocabulário, versão de schema e verificação de equivalência numérica `< 1e-4`).
- **Componentes envolvidos:** `aegiscr.decision` (`StrategicModeContext`, `EntityAttentionPolicy`, `LegalPlacementMask`, `ActionDecoder`, `OnnxPolicyRunner`).
- **Tecnologias recomendadas:** PyTorch 2.x (definição e treino na nuvem), ONNX Runtime CPU (`CPUExecutionProvider`, `<= 10 ms` no Ryzen 5 5500X3D), `numpy`.
- **Dependências:** **Fase 1** (`CanonicalCardID`, geometria) e **Fase 4** (`MatchState`, `TacticalAnalyzer`, `OpponentProfiler`, `PendingActionLedger`).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/decision/
  ├── strategic_context.py
  ├── policy_net.py           # EntityAttentionPolicy (PyTorch)
  ├── legal_mask.py           # LegalPlacementMask (testada vs engine.check_deploy)
  ├── decoder.py              # ActionDecoder (temperatura, gate, alinhamento treino/live)
  ├── onnx_policy.py          # Export + OnnxPolicyRunner
  └── reranker.py             # Interface de reranking top-K (simulação/offline)
  tests/unit/decision/ (test_legal_mask.py, test_policy_shapes_equivariance.py, test_onnx_parity.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - `LegalPlacementMask` tem **0% de divergência** contra `check_deploy` do simulador em 10.000 estados aleatórios de 20+ decks.
  - Teste de equivariância prova que permutar a ordem das 4 cartas na mão permuta exatamente os logits de slot e mantém `act_vs_wait`, `value` e `tile` invariantes (`max_diff < 1e-5`).
  - Export ONNX passa em paridade numérica (`max_abs_diff < 1e-4`) e executa inferência CPU local em **`<= 10 ms` P95** (batch=1, 64 entidades).
  - Modelo suporta extensão de vocabulário (`grown_rows`) sem alterar saídas de cartas existentes (`max_diff == 0`).
- **Testes necessários:** Testes de equivariância de mão/deck, simetria esquerda-direita (espelhamento), exaustividade de `LegalPlacementMask` contra o motor, paridade PyTorch ↔ ONNX, benchmark de latência e memória em CPU.
- **Riscos específicos da fase e mitigações:**
  - *R09 (acoplamento a um único deck):* mitigado por ponteiro de cartas e embeddings por identidade.
  - *R10 (divergência entre decodificador de treino e inferência):* mitigado unificando `ActionDecoder` em um único módulo compartilhado.
- **Evidências para aprovação da fase:** Suite de testes de equivariância/máscara/paridade ONNX 100% verde, perfil de parâmetros (~2–5M) e benchmark de latência P50/P95/P99 no Ryzen 5 5500X3D.

---

### Fase 6 — Ataque, Defesa e Contra-Ataque

- **Objetivo:** Implementar a Camada 3 de especialistas táticos e guardrails (`DefenseModule`, `OffenseModule`, `CounterAttackModule`, `SafetyShield`) com interface transparente sobre os logits/candidatos da `EntityAttentionPolicy`, garantindo segurança contra erros críticos sem mutilar a política neural.
- **Funcionalidades:**
  - `DefenseModule`:
    - Priorização quantitativa de ameaças por rota (usando `TacticalAnalyzer` + custo de ignorar `threat_value`).
    - Avaliação geométrica de *kite* / *pull* central (cobertura dupla das duas torres princesas calculada da geometria real, não por tiles mágicos fixos, estilo `ClashAI/doctrine.py:54-71` `[VERIFICADO]`), anti-overcommit (conta defensores aliados já em campo) e proteção contra desperdício de feitiço em alvo imune (ex.: Log em tropas puramente aéreas).
  - `OffenseModule`:
    - Análise de sinergia de *push* (tanque + suporte + feitiço de limpeza), exploração de janelas onde o counter principal do adversário está fora de rotação (`BeliefTracker` + `OpponentProfiler`), pressão em rota dupla (punição de investimento pesado inimigo no fundo) e avaliação de finalização segura por feitiço em *overtime/tiebreaker* (com proteção anti-overkill se a torre já estiver caindo).
  - `CounterAttackModule`:
    - **Decisão explícita e independente pós-defesa:** quando uma defesa é concluída com tropas sobreviventes (avaliando HP restante, classe, posição relativa à ponte, elixir próprio disponível, cartas de suporte na mão e estimativa de elixir/ciclo do adversário), decide estruturadamente entre **(a) converter em contra-ataque coordenado** (ex.: enviar win-condition/suporte sincronizado à frente/atrás dos sobreviventes) vs **(b) conservar elixir e aceitar dano residual** (evitando suicídio sem recursos).
  - `SafetyShield`:
    - Guardrails leves e auditáveis: bloqueia jogadas ilegais, bloqueia ações baseadas exclusivamente em `UNKNOWN_UNIT` de baixíssima confiança (proteção contra alucinações visuais), previne vazamento prolongado de elixir em 10/10, e aplica **registro explícito de motivo (`override_reason`)** em toda intervenção para que o MLOps meça se o guardrail está ajudando ou atrapalhando.
  - `TopKReranker` (opcional em simulação/offline): avalia top `K=4..8` ações da política via rollouts curtos (`crforge` `fork_from`) com determinização de mão oculta do adversário.
- **Componentes envolvidos:** `aegiscr.decision` (`DefenseModule`, `OffenseModule`, `CounterAttackModule`, `SafetyShield`, `TopKReranker`).
- **Tecnologias recomendadas:** Python 3.12 + `numpy` + catálogo de atributos de cartas (`aegiscr.core.catalog`) — **zero strings de nomes hardcoded** (todos os grupos como win-conditions, anti-aéreos, splash e swarms são derivados automaticamente dos atributos numéricos/tags do catálogo, eliminando bugs como os 5 nomes quebrados do `RoyaleBot/play_via_crbab.py:241-258` `[VERIFICADO]`).
- **Dependências:** **Fase 4** (`TacticalAnalyzer`, `BeliefTracker`, `OpponentProfiler`) e **Fase 5** (`StrategicModeContext`, `EntityAttentionPolicy`, `LegalPlacementMask`).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/decision/
  ├── defense.py              # DefenseModule
  ├── offense.py              # OffenseModule
  ├── counter_attack.py       # CounterAttackModule
  ├── safety_shield.py        # SafetyShield + telemetria de intervenções
  └── tactical_composer.py    # Fusão auditável Camada 1 + Camada 2 + Camada 3
  tests/scenarios/tactical/ (test_defense_drills.py, test_offense_drills.py, test_counterattack_drills.py, test_safety_shield.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Bateria de **>= 40 cenários táticos determinísticos** no simulador (defesa de win-con, kite/pull, anti-aéreo, swarm, punição de counter fora de ciclo, decisão positiva e negativa de contra-ataque, finalização em OT, rejeição de alucinação `UNKNOWN_UNIT`) com **>= 90% de aprovação**.
  - `0` strings de carta hardcoded fora do catálogo (validado por teste estático).
  - Latência somada da Camada 3 `<= 2 ms` P95.
  - Modo de ablação `shield=off` vs `shield=on` funcional para medição científica na Fase 9.
- **Testes necessários:** Drills determinísticos no simulador para ataque, defesa, contra-ataque (casos "converter" e casos "segurar elixir"), testes adversariais com detecções ruidosas/falsas, teste de invariância de nomes de catálogo e benchmark de latência.
- **Riscos específicos da fase e mitigações:**
  - *R07 / R10 (guardrails criando estados OOD ou nomes quebrados):* mitigado por atributos do catálogo (sem strings soltas), intervenções suaves/auditadas (`override_reason`) e testes pareados `neural-only` vs `híbrido`.
- **Evidências para aprovação da fase:** Relatório da suíte de >= 40 cenários táticos (pass/fail por categoria), log de auditoria sem strings hardcoded e perfil de latência `<= 2 ms`.

---

### Fase 7 — Treinamento

- **Objetivo:** Executar na nuvem (GPU CUDA) o pipeline completo de treinamento em 4 estágios — Visão (já validada na Fase 3 e reintegrada), Behavioral Cloning multi-deck com degradação visual, RL PPO + Liga PFSP com âncora KL e shaping potencial consistente, e currículo tático direcionado — produzindo um checkpoint `champion` validado estatisticamente.
- **Funcionalidades:**
  - **Estágio 1 — Behavioral Cloning (SL):** pré-treino da `EntityAttentionPolicy` sobre milhões de decisões humanas (`IL_Replay`) com ponderação `1/sqrt(deck_rows)`, espelhamento `p=0,5`, e mistura limpo + `VisionDegradationSim` + `command_delay_ticks=20..26`.
  - **Estágio 2 — RL PPO + Liga Self-Play:**
    - *Critic Burn-in:* congela o ator nas primeiras atualizações para calibrar a cabeça de valor (evita destruição inicial da política BC).
    - *PPO-clip + Âncora KL adaptativa:* `beta` adaptativo mirando `kl_target` em relação ao modelo BC congelado + perda auxiliar de *demo-BC* em mini-batch (receita comprovada em `ClashAI` e `Hasty-CR` `[VERIFICADO]`).
    - *Potential-Based Reward Shaping consistente:* mesmo `gamma` exato no GAE e no potencial `Φ` (corrigindo o mismatch `0,995` vs `0,997` do `RoyaleBot/train.py:59` `[VERIFICADO]`), antissimétrico (zero-sum) e com contagem de coroas `0..3` validada.
    - *Liga PFSP multi-deck:* pool com âncora `[0]` imutável, snapshots históricos, exploiters e randomização de estilo de oponente; crítico privilegiado (`OtherSeat`) opcional enquanto o ator permanece 100% `require_fair`.
    - *Credit Assignment Contrafactual:* forks seletivos (`crforge` `fork_from`) em momentos de alto impacto (defesa crítica, contra-ataque, feitiço de valor) para reduzir variância.
    - *Supervisor de Treino (`TrainingGuard`):* monitora `plays/min`, entropia por cabeça, concentração de tiles (`exploit_probe`), drift de KL e executa parada/rollback automático em caso de colapso (prevenindo regressões como `league_hog26_g2` `[VERIFICADO]`).
  - **Estágio 3 — Currículo Tático e Probes Adversariais:** episódios curtos (mid-game) focados em defesas críticas, contra-ataques, overtime/tiebreaker, pressão dupla e visão severamente degradada.
- **Componentes envolvidos:** `aegiscr.training` (`bc_trainer.py`, `ppo_trainer.py`, `league_manager.py`, `reward_shaping.py`, `cf_credit.py`, `curriculum.py`, `training_guard.py`), `aegiscr.sim`, `aegiscr.decision`.
- **Tecnologias recomendadas:** PyTorch 2.x + CUDA (BF16/AMP, DDP se multi-GPU), `crforge-env` vetorizado (`VectorEnv`), `RoyaleSimAdapter` (para ablações), `tensorboard`/`wandb` ou logs JSONL estruturados, exportação `.safetensors` + `.onnx`.
- **Dependências:** **Fase 2** (simulador + replays + `VisionDegradationSim`), **Fase 4** (`MatchState`), **Fase 5** (`EntityAttentionPolicy`) e **Fase 6** (cenários táticos + `SafetyShield`).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/training/
  ├── bc_trainer.py
  ├── ppo_trainer.py
  ├── league_manager.py
  ├── reward_shaping.py
  ├── cf_credit.py
  ├── curriculum.py
  ├── training_guard.py
  └── export_release.py
  scripts/cloud/ (run_bc.sh, run_ppo_league.sh, run_curriculum.sh)
  tests/unit/training/ (test_reward_invariance.py, test_gae_masking.py, test_training_guard.py, test_pfsp.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Modelo BC atinge `card_top1` e `tile_1t` superiores ao baseline de frequência e supera `ScriptedBot` em múltiplos decks com disciplina de elixir compatível com humanos (`<= 15%` de jogadas em `<= 3` elixir fora de emergência, contrastando com `52%` no `RoyaleBot` `[VERIFICADO]`).
  - Modelo RL pós-liga supera o modelo BC em **avaliação pareada held-out (ambos os assentos, mesmas seeds)** tanto em **Simulação Limpa** quanto em **Simulação com `VisionDegradationSim`**, com **limite inferior do IC 95% (Wilson/Cluster Bootstrap) > +3,0 pp** e **zero violações** dos critérios anti-exploit (`plays/min` dentro de `[0,8x, 1,2x]`, sem concentração anômala de tiles, ganho positivo antes do fim de scripts).
  - Checkpoint final exportado para ONNX com paridade validada e rodando `<= 10 ms` no host local.
- **Testes necessários:** Testes unitários de invariância telescópica do shaping potencial (Ng et al.), testes de GAE com autoreset/truncamento, smoke test de 1 update PPO ponta-a-ponta, verificação de zero vazamento no ator privilegiado, e avaliação pareada held-out multi-deck.
- **Riscos específicos da fase e mitigações:**
  - *R09 (colapso de política / regressão entre gerações):* mitigado por critic burn-in, KL leash adaptativo, `TrainingGuard` e promoção exclusiva por delta pareado held-out.
  - *R07 (overfitting ao estado perfeito):* mitigado por `VisionDegradationSim` + `command_delay_ticks` ativos no treino.
  - *R08 (custo cloud):* mitigado por smoke checks locais antes de lançar runs cloud e checkpointing resumível.
- **Evidências para aprovação da fase:** Curvas de perda/entropia/KL/explained_variance, relatório de `exploit_probe`, tabela pareada BC vs RL (Sim Limpo e Sim Degradado) com IC 95% e hash SHA-256 do pacote ONNX exportado.

---

### Fase 8 — Aprendizado Contínuo (MLOps Governado)

- **Objetivo:** Construir o ciclo fechado e seguro de melhoria contínua pós-implantação — coletando telemetria estruturada, minerando falhas de visão e decisão, gerando novos dados de treino e aplicando **portões obrigatórios de promoção e rollback** (jamais alterando pesos ao vivo sem validação).
- **Funcionalidades:**
  - `TelemetryCollector`: registra trajetórias compactas em Parquet (decisões, latências, `override_reason`, confiança de visão, placar) e salva frames difíceis (`low_conf`, conflito de lado, erros de HUD) respeitando cota de disco local (`<= 10 GB` em buffer circular).
  - `FailureMiner`: analisa automaticamente partidas/replays gravados e classifica falhas em 4 filas acionáveis: (1) erros de CV / classes novas -> fila de rotulagem ativa; (2) falhas defensivas / dano evitável -> novos cenários de currículo; (3) trocas negativas de elixir / spam em elixir baixo; (4) contra-ataques desperdiçados ou suicidas.
  - `ModelRegistry`: armazenamento imutável de artefatos com papéis explícitos (`champion`, `challenger`, `fallback`), vinculando cada versão a `code_sha`, `dataset_sha`, `vision_calibration_sha` e relatório de avaliação.
  - `PromotionGate`: pipeline automatizado exigindo **aprovação sequencial em 4 portões** antes de promover qualquer `challenger` a `champion`:
    1. Regressão de drills táticos (`>= 90%`, zero regressão em casos críticos);
    2. Liga held-out com ruído visual (`IC 95% > 0`, zero alertas `exploit_probe`);
    3. Shadow replay em vídeos reais (sem degradação de latência, concordância e taxa de intervenções do `SafetyShield`);
    4. Canário controlado A/B em ambiente autorizado -> promoção ou rollback instantâneo (1 comando) para `fallback`.
- **Componentes envolvidos:** `aegiscr.learning` (`TelemetryCollector`, `FailureMiner`, `ModelRegistry`, `PromotionGate`), `aegiscr.eval`.
- **Tecnologias recomendadas:** `pyarrow`/`parquet`, `sqlite3`, `pydantic`, hashing SHA-256 atômico (escrita `.tmp` + `os.replace`).
- **Dependências:** **Fase 2** (telemetry store), **Fase 3** (coleta de hard frames), **Fase 7** (pipeline de retreinamento offline e exportação de checkpoints).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/learning/
  ├── telemetry_collector.py
  ├── failure_miner.py
  ├── active_labeling.py
  ├── model_registry.py
  └── promotion_gate.py
  tests/unit/learning/ (test_registry_atomic.py, test_promotion_gate.py, test_failure_miner.py, test_rollback.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Ciclo simulado completo (`coleta -> mineração -> geração de cenário/dataset -> treino challenger -> avaliação nos 4 portões -> rejeição de candidato degradado E promoção de candidato superior -> rollback em < 5 s`) executado com 100% de determinismo.
  - Garantia estrutural (verificada por teste) de que o runtime de inferência abre pesos em modo estritamente read-only e nunca executa `optimizer.step()` ao vivo (contrastando com `Hasty-CR/rl_policy.py:372-558` `[VERIFICADO]`).
  - Cota de disco do buffer circular respeitada sob estresse contínuo.
- **Testes necessários:** Testes de rejeição automática de candidato com regressão tática/latência/exploit, teste de atomicidade do registry, teste de rollback instantâneo e teste de limite de disco do coletor.
- **Riscos específicos da fase e mitigações:**
  - *R10 (corrupção de modelo em produção):* mitigado por imutabilidade, escrita atômica e 4 portões obrigatórios.
  - *R02 / R03 (drift de patches):* mitigado pelo `FailureMiner` detectando queda de confiança média da visão e acionando coleta/re-calibração.
- **Evidências para aprovação da fase:** Log completo de um ensaio de promoção + um ensaio de rejeição automática + um ensaio de rollback, e prova de imutabilidade de pesos no runtime.

---

### Fase 9 — Avaliação e Otimização

- **Objetivo:** Executar auditoria quantitativa rigorosa em todos os 4 regimes de avaliação (Simulação Limpa, Simulação com Ruído Visual, Shadow Replay em vídeos reais e Testes em Ambiente Autorizado), realizar estudos de ablação dos componentes e otimizar latência/memória no host local Windows RX 580.
- **Funcionalidades:**
  - Harness unificado `aegiscr.eval` com separação estrita de métricas por regime (proibido misturar resultados de simulador com resultados reais):
    - Win rate pareado em ambos assentos com IC de Wilson 95% e Cluster Bootstrap por `battle_tag`;
    - Métricas estratégicas: disciplina de elixir (% de jogadas `<= 3` elixir, elixir médio ao jogar, vazamento médio), taxa de sucesso defensivo, taxa de conversão de contra-ataques, `plays/min`, taxa de intervenção do `SafetyShield` e taxa de ações rejeitadas.
  - Estudos de ablação controlados: (a) BC vs RL; (b) `EntityAttentionPolicy` pura vs com `SafetyShield`/`CounterAttackModule`; (c) `BeliefTracker` ligado vs desligado; (d) `KinematicPredictor` ligado vs desligado; (e) `Sim Limpo` vs `VisionDegradationSim`.
  - Otimização para o host local (Ryzen 5 5500X3D + RX 580 DirectML): perfilamento de cauda (`P99` e `max`, eliminando spikes de 3,4 s como os vistos em `RoyaleBot/crbab_*.jsonl` `[VERIFICADO]`), ajuste de `intra_op_num_threads`, pré-alocação de buffers NumPy/ONNX, quantização opcional (FP16/INT8 se sem perda de mAP/política) e redução de pressões de GC Python.
- **Componentes envolvidos:** `aegiscr.eval` (`suite.py`, `stats.py`, `ablation.py`, `shadow_eval.py`, `profiler.py`), ajustes direcionados em `aegiscr.vision`, `aegiscr.state`, `aegiscr.decision`.
- **Tecnologias recomendadas:** `onnxruntime-directml`, `numpy`, `scipy`/`wilson` puro Python, `py-spy`/`cProfile`, `pytest-benchmark`.
- **Dependências:** **Fase 6** (módulos táticos), **Fase 7** (checkpoints BC e RL treinados) e **Fase 8** (telemetria e registry).
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/eval/
  ├── suite.py
  ├── stats.py               # Wilson CI + Cluster Bootstrap + McNemar
  ├── ablation.py
  ├── shadow_eval.py         # Replay de gravações reais com overlay de decisões
  └── profiler.py            # P50/P95/P99/max por estágio + RAM + VRAM
  tests/benchmarks/ (bench_e2e_pipeline.py, test_eval_stats.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - Orçamento de latência ponta-a-ponta local atendido em 1.000 ciclos consecutivos: **P50 `<= 55 ms`**, **P95 `<= 65 ms`**, **P99 `<= 90 ms`**, **zero spikes `> 250 ms`**; RAM do processo `<= 2,5 GB`; VRAM RX 580 `<= 2,0 GB`.
  - Tabela de ablação comprovando ganho estatisticamente significativo do sistema completo sobre cada baseline degradado (ou remoção/simplificação imediata de qualquer componente que não comprove ganho — princípio Ponytail).
  - Taxa de rejeição de comandos pelo executor `< 2%` em shadow/simulação de atraso.
- **Testes necessários:** Benchmarks reprodutíveis de latência/RAM/VRAM, testes estatísticos unitários (Wilson/Bootstrap/McNemar), bateria completa de ablações e shadow evaluation sobre vídeos reais gravados em múltiplas arenas/decks.
- **Riscos específicos da fase e mitigações:**
  - *R04 (spikes de latência de cauda):* mitigado por pré-alocação de buffers, tuning de GC e isolamento de threads de I/O/logging.
  - *R07 (excesso de confiança em métricas de simulação):* mitigado exigindo relatório separado de Shadow Replay com visão real.
- **Evidências para aprovação da fase:** Relatório de ablação completo com IC 95%, histograma de latências P50/P95/P99/Max no host local, perfil de RAM/VRAM e relatório de Shadow Replay.

---

### Fase 10 — Integração e Validação Final

- **Objetivo:** Integrar todos os subsistemas no orquestrador assíncrono `aegiscr.runtime` com executor desacoplado, observabilidade ao vivo, controles operacionais (`start/pause/stop/rollback`), soak tests de estabilidade e entrega do pacote operacional pronto e documentado.
- **Funcionalidades:**
  - `aegiscr.runtime`: orquestrador assíncrono desacoplando captura, percepção (`DirectML`/`CPU`), estado, decisão, atuação (executor com `PendingActionLedger`, `TargetGuard` e fila bounded `maxsize=1` para nunca acumular frames velhos) e telemetria.
  - API local + painel leve de inspeção/observabilidade (FastAPI REST + WebSocket apenas em `127.0.0.1` com `SameOriginOnly`, estilo `CRBAB` `[VERIFICADO]`): exibe arena reconstruída, entidades + confiança (`UNKNOWN_UNIT`), elixir próprio e intervalo `[min,mode,max]` inimigo, modo estratégico ativo, decisão escolhida, intervenções do `SafetyShield` e latências ao vivo.
  - Tratamento robusto de falhas e recuperação automática (queda de captura/ADB, transição limpa entre partidas com reset completo de `BeliefTracker`/`PendingActionLedger`/`OpponentProfiler`/`TowerHPReader`, modo *dry-run / shadow* sem cliques para inspeção segura).
  - Empacotamento operacional final (scripts de inicialização sem paths hardcoded, checklist de calibração de perfil, guia de rollback e documentação de operação).
- **Componentes envolvidos:** `aegiscr.runtime` (`orchestrator.py`, `executor.py`, `api.py`, `dashboard/`), integração ponta-a-ponta de todos os pacotes `aegiscr.*`.
- **Tecnologias recomendadas:** `fastapi`, `uvicorn`, `websockets`, `asyncio`, `threading`, HTML/JS leve para painel local (sem build pesado), `adb shell -T` persistente (para ambientes autorizados de teste/emulador).
- **Dependências:** **Fases 1 a 9** integralmente aprovadas.
- **Arquivos e módulos previstos:**
  ```text
  src/aegiscr/runtime/
  ├── orchestrator.py
  ├── executor.py             # DryRunExecutor + AuthorizedAdbExecutor + TargetGuard
  ├── api.py                  # REST/WS localhost + SameOriginOnly
  └── ui/index.html           # Painel de observabilidade ao vivo
  scripts/ (run_aegiscr.ps1, run_shadow.ps1, rollback_model.ps1)
  tests/e2e/ (test_full_lifecycle.py, test_fault_recovery.py, test_soak_shadow.py)
  ```
- **Critérios de conclusão (Go/No-Go):**
  - **Soak test de 4 horas contínuas** (em simulação ao vivo + shadow replay + partidas autorizadas de teste) com **0 crashes**, **0 memory leaks** (deriva de RAM `< 5%`), **0 erros DirectML/WHEA**, reset 100% limpo entre partidas e latência dentro das metas da Fase 9.
  - Teste de injeção de falhas (desconexão simulada de captura, frames corrompidos, menu inesperado, transição rápida fim-de-jogo -> nova partida) recuperado automaticamente em `< 3 s` sem emitir ação ilegal.
  - Validação completa de compliance: auditoria automatizada confirmando zero imports proibidos (`frida`, `/proc/*/mem`, `ctypes` de escrita de processo) e `TargetGuard` ativo.
  - Relatório final de validação cobrindo os 4 regimes de teste separadamente e manual operacional validado em instalação limpa do `.venv`.
- **Testes necessários:** Testes E2E de ciclo de vida (`LOBBY -> IN_GAME -> END_OF_GAME -> LOBBY`), injeção de falhas de transporte/visão, soak test de 4 horas, teste de `DryRunExecutor`, teste de rollback em runtime e auditoria automatizada de compliance.
- **Riscos específicos da fase e mitigações:**
  - *R04 / R08 (instabilidade térmica ou leak de memória em execução longa):* mitigado pelo soak test de 4 horas monitorando RAM, VRAM e latências P99.
  - *R11 (execução em ambiente não autorizado):* mitigado por `TargetGuard` + modo `DryRunExecutor` como padrão seguro.
- **Evidências para aprovação da fase:** Relatório do soak test de 4 horas (métricas de RAM/VRAM/FPS/latência), log dos testes de injeção de falhas e recuperação, saída do auditor de compliance e aprovação final de prontidão operacional.
