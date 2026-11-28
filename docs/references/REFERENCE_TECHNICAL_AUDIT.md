# Auditoria Técnica Individual das Referências — `Referencias/`

> **Objetivo (Etapa 1):** Consolidar a auditoria técnica verificada diretamente em código-fonte, arquivos de configuração, modelos/checkpoints, logs e testes de **todos** os projetos e artefatos presentes em `C:\Users\Renan\IA-Clash\Referencias\` (8 projetos principais + 3 grupos de artefatos standalone), servindo de base factual para o projeto independente **`AegisCR`**.
>
> **Convenção de Evidência (obrigatória):**
> - `[VERIFICADO]` — confirmado diretamente em código-fonte, metadados/hashes, saída Git, logs reais ou execução read-only.
> - `[DOCUMENTADO]` — afirmado em README/docs/comentários/logs externos sem verificação empírica independente no ambiente local.
> - `[HIPÓTESE]` — inferência técnica sustentada por evidências de código.
> - `[DESCONHECIDO]` — dado ausente nos artefatos presentes em disco.
>
> **Restrição de Conformidade:** Nenhum mecanismo de leitura de memória (`/proc/<pid>/mem`), injeção Frida, hooking nativo ou bypass de anti-cheat encontrado em `cr-memory-reader` ou `Hasty-CR` (Gen-3) será adotado no `AegisCR`; esses componentes são auditados estritamente para compreensão do modelo de estado do jogo `[VERIFICADO]`.

---

## Sumário Executivo das Referências Auditadas

| Referência | Tipo / Estado Git | Paradigma Real Verificado | Papel Principal no Estudo do `AegisCR` |
|---|---|---|---|
| **1. `ClashAI`** | Git limpo (`d0bf729`, shallow) `[VERIFICADO]` | Híbrido Profundo (Transformer IL → PPO Self-Play/PFSP + KL leash + CRN counterfactual + overrides) `[VERIFICADO]` | Contrato `BoardState` + `degrade()` + `BoardWarp` + `OppElixirCounter`/`HandBelief` + `GenModel` + `rl_gate` |
| **2. `ClashRoyaleBuildABot`** | Git sujo (`b7053dc`, 3 atrás, 15 mod + 3 untracked) `[VERIFICADO]` | Híbrido (CV ONNX + Tracking α-β/Húngaro + Regras ou Bridge HTTP/WS/MCP) `[VERIFICADO]` | Pipeline HUD ONNX leve (embeddings + CTC), API REST/WS/MCP + `PendingPlay`, `UnitTracker`, `game_data.json` |
| **3. `cr-memory-reader`** | Git limpo (`9af94ca`, completo) `[VERIFICADO]` | Engenharia Reversa / Introspecção de Memória (não-compliant) `[VERIFICADO]` | Apenas semântica legal do domínio (20 Hz, `18×32`, fog-of-war do servidor, lag ~1 s de deploy, dupla contagem de spawns) |
| **4. `crforge`** | Git limpo (`c41d50bb`, completo) `[VERIFICADO]` | Simulador determinístico tick-exact data-driven + plataforma RL/SL/Busca `[VERIFICADO]` | Gêmeo digital primário de treino/validação offline (100% conformidade em 20.763 jogos), `Schema v4`/`Fields`, `fork_from` |
| **5. `Hasty-CR`** | Git sujo (`strategic-ai` @ `ac4ef71`, 18 mod + 13 untracked; 2 sub-repos em `vendor/`) `[VERIFICADO]` | Híbrido 6-paradigmas em 3 gerações coexistentes (Sim Python + PPO CNN + Transformer AWR + Regras + Bandit + `/proc/mem`) `[VERIFICADO]` | `TokenPolicy`, receita anti-colapso RL (`rl_supervisor`/`exploit_probe`), `PrintWindow` 4 ms, anti-padrão do bug de 4 coroas e PPO online sem gate |
| **6. `KataCR`** | Git sujo (`36ceb9f`, 14 mod + `run_katacr.bat` + `runs/`/`logs/`/`tests/`) `[VERIFICADO]` | Percepção SL+Tracking + Offline RL / Return-Conditioned BC (`StARformer_3L`) `[VERIFICADO]` | Gerador sintético em 4 camadas com SAM, truque `padding_belong` no YOLO, `CRBYTETracker`, pareamento barra↔corpo e port Windows |
| **7. `RoyaleBot`** | Sem `.git` (4 gerações locais) `[VERIFICADO]` | Híbrido SL (BC) → RL (PPO Liga) + Visão YOLO11s DirectML + Roteador heurístico Hog 2.6 (`play_via_crbab.py`) `[VERIFICADO]` | Régua pareada `ghosts.py` (`crowns_at_script_end`), travas `rhythm.py`, config DirectML RX 580 e diagnóstico empírico do sim-to-real gap |
| **8. `RoyaleGym`** | Git limpo (FF-merged `bb41464 -> 9495447`) `[VERIFICADO]` | Framework modular de ambientes RL (Gymnasium/PettingZoo) sobre `RoyaleSim` Rust + `MockEngine` `[VERIFICADO]` | Arquitetura de 5 ABCs, `PlacementOracle`, `ElixirLaw`/`MatchMemory`, `evaluate` com Wilson CI, `StateMutator` e motor secundário |
| **9. Artefatos Standalone** | `runs/live_logs/` (8 `.jsonl`), `start_royale_ai.ps1`, 6 `.zip` raiz `[VERIFICADO]` | Logs reais pré-fix, launcher CRBAB+RoyaleBot, backups byte-idênticos de modelos `[VERIFICADO]` | Evidência de falhas reais em produção (falsos positivos de menu, `enemy_plays=483`, path drift, integridade SHA-256) |

---

## 1. `ClashAI`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\ClashAI` | **Git:** limpo, shallow clone, `main` @ `d0bf72928e788a69e9b249e945da7d1f4f502501` (`origin/main` sincronizado, `0/0`) `[VERIFICADO]`.

### 1.1 Arquitetura
- **Propósito e organização:** Projeto de pesquisa em RL/IL para Clash Royale (foco principal no deck X-Bow `"icebow"`, com infraestrutura generalista multi-deck e suporte a `"hogeq"`) sem código de captura/visão ao vivo (`README.md:1-20`) `[VERIFICADO]`.
- **Layout verificado:** `pipeline/` (120 arquivos, 109 `.py`, 35.516 LOC — núcleo ativo de observação, modelos Transformer, IL, PPO, avaliação e adaptadores `RoyaleSim`/`crforge`), `icebow/` (26 arquivos, 19.103 LOC) e `hogeq/` (26 arquivos, 17.635 LOC — 18/26 arquivos byte-idênticos entre si, contendo simulador legado `src/clashrl/sim/engine.py` de 6.926 LOC), `scratchpad/gauntlet/L68..L74/` (9 artefatos JSON/Python congelados, incluindo `loadable_decks.json` com 183 decks meta e 24 modelos de habilidades), e `tools/` (8 arquivos para ingestão de `VanguardX101/IL_Replay`) `[VERIFICADO]`.
- **Fluxo de dados e armazenamento:** Replays (`VanguardX101/IL_Replay` via `tools/hf_to_crawl.py`) → motor driven (`RoyaleSim`/`crforge`) → datasets `.npz` ou `.npy` em `mmap_mode="c"` (até ~27 GB, `train_gen.py:138-142`) → IL (`train_s1.py`/`train_gen.py`/`train_memory.py`) → PPO on-policy com spool assíncrono em `/dev/shm` (`loop_learner.py:9-10`) → checkpoints `.pt` (nenhum `.pt` ou `.npz` está versionado no repo) `[VERIFICADO]`.

### 1.2 Tecnologias
- **Linguagem:** Python 3.10+ `[VERIFICADO]`.
- **Dependências em `requirements.txt:1-6`:** `numpy>=1.26`, `PyYAML>=6.0`, `torch`, `msgspec`, `royalesim`, `royalegym` `[VERIFICADO]`.
- **Dependências importadas mas ausentes de `requirements.txt`:** `polars` (`tools/hf_to_crawl.py:40`), `jpype` (`pipeline/crforge_core.py:85`), `orjson` (opcional em `pipeline/fast_obs.py:21`), `pytest` (`pipeline/tests/`) `[VERIFICADO]`.
- **Runtimes pinados (`pipeline/royale_runtime.py:16-69`):** `L71` (`royalesim 0.1.13`/`royalegym 0.1.15`), `L73` (`0.1.17`/`0.1.18`), `20261016-linux` (`0.1.35`/`0.1.23`), e adaptador `crforge` pinado em `ad8ef3a5...` (`crforge_core.py:59`) `[VERIFICADO]`.

### 1.3 Algoritmos
- **Observação e degradação realista (`pipeline/obs_contract.py:245-670`, `e1_view.py:35-120`):** até 64 tokens de entidade (`F=14` features + Fourier 8 frequências) sobre 233 classes (`vocab.py:15-56`), 64 projéteis + 32 AoEs (`projectile_observation.py:18-45`), 70 escalares, e função `degrade()` simulando erros calibrados de CV (`recall=0.855`, `precision=0.886`, `pos_sigma_tiles=0.45`, `unknown_team_rate=0.25`, `wrong_team_rate=0.15/0.40`, ocultando HP/elixir inimigo) `[VERIFICADO]`.
- **Redes neurais (`model_v3.py:78-165`, `model_gen.py:65-600`):** Transformer Encoder Pre-Norm (`d=128`, 4 camadas, 4 cabeças) fundindo entidades em 144 patches (`9×16` via `scatter_add_`) + cabeça espacial fatorada em meia-casa `36×64 = 2.304` células; `GenModel` adiciona ponteiros equivariantes sobre a mão/deck e módulos **zero-init** (`CellRefine` Conv2d dilatadas 1/2/4/8, `MemoryEncoder` 2 camadas `d=64`, `MemoryAux`, `DeckEncoder`, passagem de mensagem no grafo de alvos `target_obs.py`) + modelo de sobrevivência discreto `slot_nll` `[VERIFICADO]`.
- **Treinamento IL + RL (`train_s1.py`, `train_gen.py`, `rl_royale.py:262-2969`, `cf_credit.py:1-140`):** IL com AdamW/OneCycleLR e flip horizontal → PPO-clip sobre log-prob fatorada `lp_gate + g*(lp_card + lp_cell)`, vantagem `match_loo` ou `gae` por tick, **Potential-Based Reward Shaping residual** (`V_eff = Phi + scale * v_net`, `reward_shaping.py:1-45`), **KL leash adaptativo** (`beta ∈ [0.03, 3.0]`, alvo `0.10`), **Decoupled PPO** (`rl_royale.py:2823-2855`), **Counterfactual Credit Assignment (CRN)** via forks do simulador (`cf_credit.py`), liga PFSP (`adaptive_opponents.py:84-120`) e multi-GPU determinístico (`learner_dp.py`) `[VERIFICADO]`.
- **Inferência, estado público e busca:** `OppElixirCounter` + `PlayDetector` (filtro de enxames/filhos por `max_hp`, `opp_elixir_count.py:41-219`), `HandBelief` Mirror-aware (`opponent_hand_v2.py`), dead-reckoning com knockback (`extrapolate.py:1-521`), `PostureHead` (`defend/balanced/pressure`), modelos tabulares de 24 habilidades (`ability_policy.py`), camada de overrides táticos opcionais (`decision_options.py:23-220`) e busca rollout 12 s offline (`search_s0.py:29-98`) `[VERIFICADO]`.

### 1.4 Funcionalidades Comprovadas
- Contrato de observação rigorosamente público (`PublicObserver`, `OppElixirCounter`, `HandBelief`, `MatchMemory`) validado em **117 testes pytest aprovados** na execução read-only (`pipeline/tests/`, `tools/tests/`) `[VERIFICADO]`.
- Artefato commitado `scratchpad/gauntlet/L74/memory/s1c/lock_head.json` registra ganho held-out (n=1.114 X-Bows) de AUC `0.5837 -> 0.6223` (Brier `0.2462 -> 0.2392`) com Memory v2 `[VERIFICADO]`.
- `RESULTS.md:5-25` reporta evolução ao vivo até 14.060 troféus e 32,7%–48,1% em Ranked (Marks CLX–CLXVI), porém **exclusivamente `[DOCUMENTADO]`** (sem checkpoints, logs ou runner ao vivo no repo) `[VERIFICADO]`.

### 1.5 Funcionalidades Incompletas ou Ausentes
- **Zero código de captura de tela, YOLO, OCR ou controle ADB ao vivo** (`detect_classes.yaml` apenas enumera classes externas) `[VERIFICADO]`.
- Nenhum checkpoint `.pt` ou dataset `.npz` distribuído `[VERIFICADO]`.
- Arquivos ausentes referenciados por código/testes: `research/ext/Royale/RoyaleSim/data/derived/cards.json`, `icebow/config/config.yaml`, `hogeq/config/config.yaml`, `tools/build_degraded.py`, e módulo `corpus_rows` importado em `pipeline/e1_pool.py:365` `[VERIFICADO]`.

### 1.6 Limitações e Bugs Verificados
- **23 falhas + 2 erros de coleta** no `pytest` read-only causados pela ausência do runtime pinado `research/ext/Royale-20261005`, `cards.json`, checkpoints privados e `tools/build_degraded.py` (`tools/tests/test_tools.py:251,258`) `[VERIFICADO]`.
- **Pacote legado `clashrl` quebrado:** `icebow/` e `hogeq/` importam 7 módulos deletados (`card_threat`, `counters`, `cycle`, `detect_obs`, `geometry_reward`, `interactions`, `reward_stats`) `[VERIFICADO]`.
- **Contradição docstring vs código:** `pipeline/decision_options.py:1` declara *"No gate, tower-HP, card-priority or reward rules"*, mas o arquivo de 2.400 LOC contém dezenas de regras de gate, tower-HP letal e prioridade de feitiços `[VERIFICADO]`.
- `opp_elixir_count.py:26-29` não contabiliza Elixir Collector nem payouts de Elixir Golem; `search_s0.py:96` vaza estado oculto nos forks (*"DISCLOSED OPTIMISM"*); `rl_royale.py` é monolítico (5.851 LOC) e acoplado a arquétipos `icebow` em vários módulos `[VERIFICADO]`.

### 1.7 Pontos Fortes
- Rigor científico e arquitetural mais avançado dentre todas as referências: contrato unificado `BoardState` + `degrade()` calibrado em ruído real, isolamento estrito de informação pública, extensões neurais zero-init, KL leash adaptativo, crítico residual baseado em potencial, atribuição contrafactual CRN e gates anti-exploit (`rl_gate.py`) `[VERIFICADO]`.

### 1.8 Pontos Fracos
- Não executa standalone no estado clonado (faltam `cards.json`, runtime pinado e camada de percepção/atuação ao vivo); forte dívida técnica no código legado duplicado (`icebow/` vs `hogeq/`) e acoplamento de heurísticas/memória a X-Bow/Rocket `[VERIFICADO]`.

### 1.9 Possibilidades de Evolução
- Generalizar `MatchMemory` e gatilhos de `cf_credit.py` para qualquer arquétipo de deck, conectar o contrato `from_live()` a um pipeline ONNX real-time e desacoplar `rl_royale.py` em componentes modulares testáveis sem artefatos privados `[HIPÓTESE]`.

### 1.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. `obs_contract.py` + `e1_view.py` (`BoardState` + `degrade()` calibrado) → inspiração direta para `aegiscr.sim.VisionDegradationSim` `[VERIFICADO]`.
2. `icebow/src/clashrl/actions.py:53-146` (`BoardWarp` piecewise-linear + `TROOP_FOOT_K=0.25`) → geometria de projeção 3D em `aegiscr.vision` `[VERIFICADO]`.
3. `opp_elixir_count.py` + `opponent_hand_v2.py` (`PlayDetector` filtrando spawns + `HandBelief` Mirror-aware) → base de `aegiscr.state.BeliefTracker` `[VERIFICADO]`.
4. `model_gen.py` (entidades + patches + ponteiro equivariante + cabeça espacial fatorada + módulos zero-init) → base de `aegiscr.decision.EntityAttentionPolicy` `[VERIFICADO]`.
5. `extrapolate.py` (dead-reckoning para lag ~1 s de deploy) e `rl_royale.py`/`rl_gate.py`/`cf_credit.py` (KL leash, shaping residual, PFSP, gates anti-exploit) `[VERIFICADO]`.

---

## 2. `ClashRoyaleBuildABot`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\ClashRoyaleBuildABot` | **Git:** sujo, `main` @ `b7053dc5cac2e0d93514fec3bac133aab19e5716`, `0` ahead / `3` behind `origin/main` (`1101189`), **15 arquivos modificados (+406/-81) + 3 untracked**, preservado intacto sem merge (8 arquivos sobrepostos com upstream + risco Android 14+ do `jpeg-server.jar` em `687bd2b`) `[VERIFICADO]`.

### 2.1 Arquitetura
- **Propósito:** Plataforma modular de percepção visual ONNX + atuação ADB com API unificada REST (`/api/*`), WebSocket (`/api/{events,states,frames}`), MCP (`/mcp`) e Web UI vanilla (`clashroyalebuildabot/web/index.html`, 722L) `[VERIFICADO]`.
- **Adaptação local verificada:** Calibrada para MuMu 720×1280 sem cutout (`constants/device_screen.py:24-31`, `constants/screenshot.py:12-71`), adicionando `TacticalPolicy` (650L), bridge `Yolo11UnitDetector` (599L, 267 classes DirectML/CPU + `Side-32` + `hp_frac` HSV + `--collect-frames`), modo `--external` + `--deck hog26` e `adb exec-out` para H.264 sem corrupção CRLF no Windows (`main.py:39-212`, `emulator.py:50-292`) `[VERIFICADO]`.
- **Concorrência e armazenamento:** 3 threads/loops desacoplados (thread H.264 `Emulator`, thread `BotController`, loop `uvicorn`/FastAPI com canais `EventHub` `maxsize=1` em frames/states). Versiona 5 modelos ONNX + `card_embeddings.npz` (`7,89 MB`) e `data/game_data.json` (`83,7 KB`); grava `debug/bot.log` (`3,17 MiB`, 25.361 linhas) `[VERIFICADO]`.

### 2.2 Tecnologias
- **Python `3.12.0`** (`uv`), `numpy==2.3.5`, `opencv-python-headless==5.1.0.95` (`PIL` banido via Ruff `pyproject.toml:99-102`), `scipy==1.18.1`, `fastapi==0.165.0`, `uvicorn==0.54.0`, `fastmcp==4.2.6`, `pydantic==2.12.5`, `av==19.0.2`, `loguru==0.8.0`, Google ADB `37.0.3` (`install.py:32-48`) `[VERIFICADO]`.
- **Substituição local crítica:** `pyproject.toml:33` declara `onnxruntime-gpu==1.32.0`, mas `.venv` local usa **`onnxruntime-directml==1.24.4`** (`DmlExecutionProvider` na RX 580); extras `dev` (`pytest`, `ruff`, `ty`) não estão instalados no `.venv` `[VERIFICADO]`.

### 2.3 Algoritmos
- **Cartas (`card_detector.py:114-169`):** Embeddings CNN 128-D (`card_embedder.onnx`, `183` artes incl. `43` evoluções `_ev1`) + distância de cosseno + `MEMORY_BONUS=0.1` + **algoritmo Húngaro (`linear_sum_assignment`)** + prontidão por `mean(std(RGB)) > 5` `[VERIFICADO]`.
- **OCR HUD (`digit_model.py:28-47`, `elixir_reader.py:43-92`, `timer_reader.py:42-115`, `tower_hp_reader.py:54-183`):** 3 CNNs compactas com decodificação **CTC gulosa** (`elixir_digits.onnx` 210 KB, `timer_digits.onnx` 218 KB, `tower_hp_digits.onnx` 1,72 MB) combinadas no diff local com validação cruzada barra rosa (`number <= bar + 2`), FSM anti-overtime falso e filtros de monotonicidade/bar-share de HP `[VERIFICADO]`.
- **Detecção de unidades:** Nativa `units_tiles.onnx` (4,39 MB, MobileNetV4 multi-escala `[DOCUMENTADO]` em `docs/bot-state.md:37`, `[1, 220, 32, 18]` para 110 unidades × 2 lados, `maximum_filter` 3×3 + `name_allies` `[VERIFICADO]`); ou local `Yolo11UnitDetector` (`yolo11s_cr.onnx` 640×640 + NMS 2 passes NumPy + `side_cls_32.onnx` + override HSV + matching barra↔unidade + `hp_frac` HSV) `[VERIFICADO]`.
- **Tracking (`unit_tracker.py:60-198`):** Filtro α-β (`0.7`/`0.4`, `MAX_SPEED=3.0`, zero em buildings) + **Húngaro** (gate `2.5` tiles, `RENAME_COST=1.0`), votação com fade `0.8`, coasting `0.6 s` e EMA `0.5/0.5` em `hp_frac` `[VERIFICADO]`.
- **Decisão:** `ScoringPolicy` (score lexicográfico exaustivo carta×tile), `TacticalPolicy` local (hierarquia Defesa > Contra-ataque `COMBO_BARREL`/`COUNTER_PUSH` > Anti-leak) ou `--external` com `PendingPlay` + `max_age` + `plays.check` `[VERIFICADO]`.

### 2.4 Funcionalidades Comprovadas
- Benchmark read-only real neste host: pipeline nativo completo em CPU (4T, `allow_spinning=0`) levou **`~29,7 ms/frame`** (`units_tiles` 19,83 ms, `card` 4,93 ms, `tower_hp` 3,75 ms, `screen` 0,53 ms, `timer` 0,38 ms, `elixir` 0,31 ms); `Yolo11UnitDetector` mediu **`32,83 ms` DirectML (RX 580)** vs **`91,49 ms` CPU** (vs `~22/167 ms` nos comentários) `[VERIFICADO]`.
- `debug/bot.log` comprova execução contínua em produção local: **1.752 jogadas de cliente externo** (reconciliadas 1:1 com as 76 partidas `RoyaleBot/runs/live_logs/crbab_*.jsonl`) + **72 jogadas `[TACTICAL]`** + **7 sessões `Yolo11UnitDetector` DirectML** `[VERIFICADO]`.
- **33 arquivos de teste (265 funções `def test_`)** + CI completo; os **6/6 testes** de `tests/test_tactical_policy.py` passaram em execução direta no `.venv` `[VERIFICADO]`.
- `units_tiles.onnx` tem apenas medição sintética de 79% recall / 91% precisão (`docs/bot-state.md:42`) `[DOCUMENTADO]`.

### 2.5 Funcionalidades Incompletas ou Ausentes
- **Zero código de treino de ML/RL** no repositório (`dev/cards`, `dev/digits`, `dev/synthetic` citados em docstrings não são públicos; apenas `dev/game_data/export_game_data.py` existe) `[VERIFICADO]`.
- Sem rastreamento de elixir/ciclo inimigo no HEAD local (`opponent_deck.py` existe apenas no commit upstream `1867065` não mesclado), sem habilidades de Campeões/Heróis e sem suporte a Tower Troops especiais `[VERIFICADO]`.
- Sem métricas de winrate em `bot.log` `[VERIFICADO]`.

### 2.6 Limitações e Bugs Verificados
1. **Race condition SD vs HD (`emulator.py:284-292`, `bot.py:226-230`):** `self.frame` e `self.hd_frame` sem lock permitem dessincronização de 1 frame entre HUD e YOLO11 `[VERIFICADO]`.
2. **Dupla inferência redundante (`screen_detector.py:81-92,131`, `state_reader.py:88,108,110`):** timer e elixir rodam 2× por frame `IN_GAME` `[VERIFICADO]`.
3. **Baseline fixo `3052/4824` em `TowerHPReader._accept_hp` (`tower_hp_reader.py:127-147`):** atrasa em 4 frames leituras com queda `>900` (quebra `tests/test_tower_hp_reader.py:65-69`) e pode rejeitar permanentemente HPs `<1000` em contas nível baixo `[VERIFICADO]`.
4. **Regressões de testes pelos diffs locais:** `bot.py:230` (`hd_image=`) viola o Protocol `StateSource` (`bot.py:66`, quebra `FakeStateReader` em `test_bot_lifecycle.py:47-49`); `OT_JOIN_CONFIRM_FRAMES=8` (`timer_reader.py:78-83`) quebra `test_timer_reader.py:29`; largura `576` quebra `test_recording.py:22-32` sob `yolo11` `[VERIFICADO]`.
5. **Código morto em `TacticalPolicy` (`tactical_policy.py:32-45`):** 6 `frozenset` de papéis (`BUILDING_CARDS`, etc.) nunca referenciados; lógica hardcoded para as 8 cartas do deck padrão `[VERIFICADO]`.
6. **Injeção falsa de `Units.KNIGHT` (`yolo11_unit_detector.py:592-598`):** toda barra inimiga órfã vira `Knight` sintético `[VERIFICADO]`.
7. **Gargalos:** `adb shell input tap` encadeado (~150–350 ms ponta-a-ponta `[HIPÓTESE]`) e reinício de `screenrecord` a cada 179 s (`emulator.py:76`) `[VERIFICADO]`.

### 2.7 Pontos Fortes
- Melhor engenharia de software de produção do conjunto: stack 100% ONNX Runtime ultraleve, API unificada REST+WS+MCP (`api/operations.py`) com `SameOriginOnly`, `PendingPlay`, `max_age` e `maxsize=1`, `CardDetector` agnóstico a deck com suporte a evoluções, OCR CTC em <4,5 ms, `UnitTracker` limpo e `game_data.json` fiel ao APK `[VERIFICADO]`.

### 2.8 Pontos Fracos
- Sem aprendizado/adaptação própria, detector nativo limitado a 110 classes sem `hp_frac`, coordenadas rígidas dependentes do aparelho e forte divergência entre o fork local e o upstream (`jpeg-server.jar` Android 14+) `[VERIFICADO]`.

### 2.9 Possibilidades de Evolução
- Atomicidade de frame `(sd, hd)` via snapshot imutável, eliminar OCR duplicado entre `ScreenDetector` e `StateReader`, calibrar HP de torres dinamicamente em `t=0..3s`, incorporar o conceito de `opponent_deck.py` e substituir `input tap` por controle via socket de baixa latência `[HIPÓTESE]`.

### 2.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. Arquitetura de interface desacoplada (`api/operations.py`, `PendingPlay`, `plays.check`, `EventHub` `maxsize=1`) → `aegiscr.runtime` e `aegiscr.state.PendingActionLedger` `[VERIFICADO]`.
2. `CardDetector` (embeddings 128-D + Húngaro + memória) e `DigitModel` CTC → Fast HUD Path de `aegiscr.vision` `[VERIFICADO]`.
3. `UnitTracker` (α-β + Húngaro + votação com fade) → base para `ArenaByteTracker` `[VERIFICADO]`.
4. `export_game_data.py` + `game_data.json` → catálogo de stats escaláveis por nível `[VERIFICADO]`.
5. Padrão de `opponent_deck.py` (commit upstream `1867065`) `[VERIFICADO]`.

---

## 3. `cr-memory-reader` *(Referência Exclusivamente Acadêmica — Não-Compliant)*

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\cr-memory-reader` | **Git:** limpo, completo (18 commits), `main` @ `9af94ca2f273ce526dda6256bdbd5d5555fb82d4` (`0/0`) `[VERIFICADO]`.
- **Nota de Compliance:** Utiliza Frida (`Interceptor.attach` / `NativeFunction` em `libg.so`) e leitura root `/proc/<pid>/mem` (`pread`/`dd`) voltados ao servidor privado `nullsroyale.rel.free 13.300.6`; **viola ToS, dispara reinício anti-Frida no cliente oficial (`x86_64/内存读取技术指南.md:34`) e é estritamente banido da arquitetura do `AegisCR`** `[VERIFICADO]`.

### 3.1 Arquitetura
- Ferramenta 100% passiva de introspecção de memória e visualização (zero política/atuação), dividida em 3 subprojetos: `deploy/` (macOS/ARM64 via Frida + Pygame), `queue_overlay/` (macOS AppKit/PyObjC overlay transparente da fila de deploy `libg+0xd309a8`), e `x86_64/` (Windows/MuMu Android 12 via binário C `cr_arm_entity_stream` lendo `/proc/<pid>/mem` + scanner Python do heap Scudo `proc_memory.py` + JSONL em `captures/`), além de `tools/` (RE estática ARM64) e `Rocca-reference/` `[VERIFICADO]`.

### 3.2 Tecnologias
- Python 3.10+, JavaScript (Frida `17.16.4` `[DOCUMENTADO]`), C17 compilado estaticamente com Zig (`cr-arm-entity-stream-x86_64`, 52.472 B ELF x86_64), `pygame`, `pyobjc` (macOS), `lief`, `capstone`, ADB root (`id -u == 0`). Não possui `requirements.txt` nem `pyproject.toml` `[VERIFICADO]`.

### 3.3 Algoritmos
- Nenhum algoritmo de IA/ML `[VERIFICADO]`. Apenas traversal de cadeias de ponteiros em `libg.so` (`hook_raw_capture.js:75-114`, `cr_arm_entity_stream.c:159-168`), varredura de classes de tamanho do alocador Scudo (`[1, 2, 15, 16]`, stride `0x10000000`, `proc_memory.py:199-350`), detecção Home/Away por `account_id`, deduplicação TTL (`queue_overlay`) e busca de xrefs ARM64 `[VERIFICADO]`.

### 3.4 Funcionalidades Comprovadas
- Leitura estrutural de `own_elixir` (`uiState+0x1e0`), `battle_clock` (`+0x220`), mão `int32[4]`, fila de próximas cartas, torres e entidades (`kind 12/13/15`, `side`, `x,y` em `0..18000 × 0..32000`, `card_id`, `level_index+1`, `hp/max_hp`) a **10 Hz** (`SNAPSHOT_INTERVAL_MS=100` em `hook_raw_capture.js:4` e `--interval-ms 100` em `capture_native_entity_stream.py:185`) `[VERIFICADO]`.
- Documentação empírica de semântica real do jogo (`x86_64/My Own Findings.md:599-674`): tick de `50 ms` (20 Hz), lag de fila de deploy ~1 s, atraso espectador ~1,5 s (30 ticks) e confirmação de que o servidor oculta mão/deck inicial inimigo (`server_hidden`) `[DOCUMENTADO]`.

### 3.5 Funcionalidades Incompletas ou Ausentes
- Zero tomada de decisão, zero atuação, zero testes automatizados (0 testes), sem leitura de elixir inimigo no código commitado (só descrito em markdown) `[VERIFICADO]`.
- Toda a arquitetura `wire v7` / SSE / cliente oficial `150535022` descrita em `x86_64/内存读取技术指南.md` (734L) **não existe no código-fonte** `[VERIFICADO]`.

### 3.6 Limitações e Bugs Verificados
1. **Visualizador ARM64 quebrado pós-commit `9af94ca` (`deploy/run_raw_capture.py:37,48-56`):** `hook_raw_capture.js` mudou para lista `runtime_snapshot["entities"]`, mas `run_raw_capture.py` nunca popula `entities{}` — o visualizador desenha **zero unidades** `[VERIFICADO]`.
2. **Caminho quebrado em x86_64 (`x86_64/deploy/minimal_visualizer.py:18`):** aponta para `x86_64/upstream-original/deploy/cards.json` (inexistente), caindo para IDs numéricos brutos `[VERIFICADO]`.
3. **Discrepância de taxa:** `README.md:6` afirma `30 Hz`, código roda a `10 Hz` `[VERIFICADO]`.
4. `deploy/minimal_visualizer.py:55,77` sujeito a `KeyError`/`TypeError`; x86_64 assume `side==0` sempre local e faz polling via `adb exec-out dd`; offsets 100% quebráveis a cada atualização de binário `[VERIFICADO]`.

### 3.7 Pontos Fortes
- Transparência na documentação do modelo de estado interno do Clash Royale (coordenadas, taxonomia de IDs `26M/27M/28M` + evoluções/heróis, limites reais de fog-of-war do servidor e semântica da fila de deploy) `[VERIFICADO]`.

### 3.8 Pontos Fracos
- Inviável para uso em produção (violação de ToS, root/Frida, acoplamento a build de servidor privado, código visualizador quebrado, zero testes) `[VERIFICADO]`.

### 3.9 Possibilidades de Evolução
- **Nenhuma evolução operacional recomendada** no eixo de leitura de memória; manter estritamente congelado como documento de referência de domínio `[VERIFICADO]`.

### 3.10 Componentes / Lições que Merecem Ser Estudadas para o `AegisCR`
- **Semântica canônica do domínio (para alimentar CV e `aegiscr.state` legalmente):** (1) grade `18×32` (`18000×32000`) e tick de `50 ms`; (2) impossibilidade estrutural de observar a mão/deck inicial inimigo (`server_hidden`) → obrigatoriedade do `BeliefTracker`; (3) atraso de fila de deploy ~1,0 s → obrigatoriedade do `PendingActionLedger` e predição cinemática; (4) filhos invocados compartilham origem do card pai → deduplicação obrigatória no `OpponentPlayDetector` `[VERIFICADO]` / `[DOCUMENTADO]`.

---

## 4. `crforge`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\crforge` | **Git:** limpo, completo, `main` @ `c41d50bb4f35ed548e39d115b4a273bf21d49729` (`0/0`, licença Apache-2.0) `[VERIFICADO]`.

### 4.1 Arquitetura
- **Propósito:** Simulador determinístico **tick-exact** de batalhas 1v1 em Java 21 orientado diretamente pelas tabelas de dados da versão do cliente (`16.635.8` / cliente `16.635.13`), com filosofia **fail-closed** (`README.md:44-55`, `ReplayScenario.java:36-44`) `[VERIFICADO]`.
- **Layout multi-projeto Gradle (`settings.gradle.kts:13-17`):** `tables/` (36 arq., decodifica LZMA/`assets.scdb`), `core/` (813 arq., motor headless zero-float), `env/` (45 arq., buffers off-heap zero-copy, `Schema v4`, `Fields v1.1`, `VectorEnv`, `LadderEnv`, `SeatView`, `ReplayLabeller`), `conformance/` (22 arq., comparação sem tolerância), `desktop/` (158 arq., LibGDX + `ModelPolicy` ONNX), e `python/crforge-env/` (48 arq., JPype zero-copy + Gymnasium + PettingZoo + `ScriptedBot` + `examples/ppo.py`) `[VERIFICADO]`.
- **Armazenamento:** tabelas em `~/.crforge/tables/<versao>/`, pins em `crforge-data.lock` e `coverage.lock`, traces delta-Zstd `.jsonl.zst`, datasets BC `.npz`, `FaultBundle` (`{replay.json, fault.json}`) `[VERIFICADO]`.

### 4.2 Tecnologias
- **JDK 21** + Gradle Wrapper `9.8.2`, Jackson `2.23.0`, Lombok `1.18.48`, Tukaani XZ `1.12`, Aircompressor Zstd `2.0.3`, `sqlite-jdbc 3.54.1.0`, **ONNX Runtime Java `1.31.1`**, LibGDX `1.14.2`, JMH `1.37`, JUnit `6.1.3` + AssertJ `3.27.7`; uso de `sun.misc.Unsafe` em `DeepCopy.java:39,78-80` `[VERIFICADO]`.
- **Python (`python/pyproject.toml`):** `>=3.10`, `jpype1 1.7.1`, `numpy>=1.26`, `gymnasium 1.4.0`, `pettingzoo 1.27.0`, `pytest 9.1.1`, `ruff 0.17.1` (`torch` opcional apenas para `examples/ppo.py`) `[VERIFICADO]`.

### 4.3 Algoritmos
- **Loop determinístico 50 ms em 13 fases (`Battle.java:39-173`):** aritmética inteira 32-bit (`FixedMath.java`: Newton `isqrt`, `SATURATED_DISTANCE=65535`), PRNG Xorshift (`BattleRandom.java:46-57`) e MT19937 variante cliente (`DeckShuffle.java:55-86`), remoção swap-with-last `[VERIFICADO]`.
- **Pathfinding e física (`RouteSearch.java:18-250`, `SpatialIndex.java:21-200`, `PushPass.java:58-200`):** A\*/Weighted Best-First em grade `36×64` (células 500 units, custos 10/14, custo 7 água para saltadores), buckets espaciais de 1024 units com bitmask O(1), repulsão por massa, VM de expressões bytecode 32-bit (`ExpressionCompiler.java`, 59 funções) e 112 classes de ações `[VERIFICADO]`.
- **Fork rápido e busca:** `DeepCopy.java:94-433` via BFS + `Unsafe` compartilhando `GameTables` imutáveis (`103–216 µs/fork` `[DOCUMENTADO]` em `docs/performance/fork.md:9-16`), primitivos `fork(seat)`, `forkFrom`, `lookahead`, `shuffleUnseenEnemyCards` (`LadderEnv.java:1140-1555`) `[VERIFICADO]`.
- **Observação zero-copy e fog-of-war:** `ByteBuffer.allocateDirect` ↔ NumPy sem cópia; `Schema v4` (`7.024` int32 + máscara `2.307` uint8 com `MASK_LANDING_TILES=2`); `Fields v1.1` (`27.017` int32 com tags `{public, seat, hidden}`, `require_fair()` e `provenance()`); `SeatView.java:45-250` oculta `WAITING_TO_DEPLOY`, `HideHealthbar` até 1º dano, `aim` inimigo e identidade de subterrâneos (`TRAIL_NAMES_CARD=false`) `[VERIFICADO]`.
- **Políticas incluídas:** `ScriptedBot` (6 regras determinísticas em `scripted.py:62-479`), exemplo CleanRL PPO DeepSets (`examples/ppo.py:90-208`) e `ModelPolicy` ONNX (`first_logp` 7 + `tile_logp` 4×576 + `value` + `TemperatureMode`) `[VERIFICADO]`.

### 4.4 Funcionalidades Comprovadas
- **Conformidade 100,0% tick-exact:** `conformance/reference-expectations/16.635.8.json` = **`1.168 / 1.168` `diagnostic_match`**; `origin/badges:score-16.635.8.json` @ `c41d50bb` = **`20.763 / 20.763` batalhas reais** (`100,0%` `to_the_end` e `ticks_agreed`, cobrindo evoluções, heróis, campeões e 4 tower troops) `[VERIFICADO]`.
- **462 arquivos `*Test.java` + 19 `python/tests/test_*.py`** com CI rigoroso `[VERIFICADO]`.
- **Benchmarks (`[DOCUMENTADO]` em Apple M4 Pro):** core `126,7k ticks/s (1T)` / `503,7k ticks/s (4T)`, Python `VectorEnv` `22,4k–63,7k env steps/s` (`318k ticks/s` em 4T), `ReplayLabeller` `~171k rows/s (8T)`, `ScriptedBot` `300-0` vs random, `examples/ppo.py` `32/32` vs random e `0/32` vs `ScriptedBot` `[DOCUMENTADO]`.

### 4.5 Funcionalidades Incompletas ou Ausentes
- **Zero bridge para jogo real** (sem CV, captura ou ADB) e **sem trainer/liga/PFSP de produção** (nem treinador BC — apenas `ReplayLabeller`) `[VERIFICADO]`.
- **2v2 / Team Battle revertido** no HEAD `c41d50bb` (PR `#916` reverteu 5 PRs) — estritamente 1v1 `[VERIFICADO]`.
- Apenas `425/946` action rows modeladas (`docs/battle-core.md:241` `[DOCUMENTADO]`), modos não-Ladder recusados fail-closed, e sem MCTS implementado apesar das primitivas de fork `[VERIFICADO]`.

### 4.6 Limitações e Bugs Verificados
- **Dependência obrigatória de assets externos (`-Pcrforge.assetSource`)** da versão alvo do cliente (`16.635.13`/`16.635.8`) — sem eles não executa testes nem `ladder` (`build.gradle.kts:16-39`) `[VERIFICADO]`.
- `DeepCopy.java:39,78-90` acoplado a `sun.misc.Unsafe` e layout interno de lambdas do JDK 21 (risco de quebra em JDK 23+) `[VERIFICADO]`.
- Reembolso invisível de campeão gera drift em `enemy_elixir`; `ReplayLabeller` a 5 ticks antecipa comandos em até 4 ticks; `CharacterEntity.java` monolítico (5.978L) `[VERIFICADO]`.

### 4.7 Pontos Fortes
- Padrão-ouro absoluto de fidelidade de simulação (100,0% em 20.763 jogos reais com evoluções/campeões/4 tower troops), throughput 3×–6× superior ao `RoyaleGym` no Python via zero-copy, fog-of-war auditável (`require_fair`/`provenance`), `fork_from` ultrarrápido e contrato ONNX pronto `[VERIFICADO]`.

### 4.8 Pontos Fracos
- Barreira operacional de fornecimento legal dos assets do cliente + JDK 21; ausência de treinador RL/BC completo e de qualquer interface com o jogo real `[VERIFICADO]`.

### 4.9 Possibilidades de Evolução
- Encapsular sob `aegiscr.sim.CrForgeAdapter`, parear com `VisionDegradationSim` e usar `fork_from` para rollouts contrafactuais (treino) e reranking top-K offline `[HIPÓTESE]`.

### 4.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. `crforge` + `crforge-env` como **motor primário de treino e avaliação offline** (`aegiscr.sim.CrForgeAdapter`) `[VERIFICADO]`.
2. `Schema v4` / `Fields v1.1` + `SeatView` + `require_fair`/`provenance` → contrato anti-leakage de `aegiscr.state` `[VERIFICADO]`.
3. `ModelPolicy` ONNX fatorado (`first_logp` + `tile_logp`, `TemperatureMode.INNER`) e `ReplayLabeller` `[VERIFICADO]`.
4. `evaluation.py` (avaliação pareada nos dois assentos com cota fixa por env) `[VERIFICADO]`.

---

## 5. `Hasty-CR`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\Hasty-CR` | **Git:** sujo na branch `strategic-ai` @ `ac4ef71194167e97f34550fc91c026b6d707a0cd` (**18 modificados +770/-193 + 13 untracked**; `origin/main` em `f9a0c4c` executou reescrita destrutiva de `-6,06M` linhas deletando `sim/` e visão — preservado intacto). Contém 2 checkouts `.git` aninhados em `vendor/`: `ClashRoyaleBuildABot` (`f89ecbf`) e `CRBot-public` (`d5579c3`) `[VERIFICADO]`.

### 5.1 Arquitetura
- **3 gerações coexistentes no disco (2.447 arquivos):** `[VERIFICADO]`
  1. *Gen 1 (`src/hastycr/`):* harness `ChimeraPipeline` baseado em `Protocol` com adaptadores para CRBAB, KataCR, `py-clash-bot` e ClashAI.
  2. *Gen 2 (`sim/`, `scripts/brain/`, `scripts/cr_bot.py`, `scripts/studio/`, `calibration/`):* simulador inteiro em Python (213 cartas), `ClashEnv`, BC + PPO CNN (20,2M params) + liga, Transformer `TokenPolicy` + AWR + `SearchAgent`, bot live com visão + regras Hog 2.6 + bandit `ExperienceBook` + Ollama opcional; **modificações locais `strategic-ai`** adicionaram deck **Giant Sparky**, habilidade Hero Giant por RGB, e **PPO online pós-partida ao vivo** (`rl_policy.py:372-558`).
  3. *Gen 3 (`scripts/gamestate/`, `tools/rs_*.py` — não-compliant para produção):* leitor C read-only `/proc/<pid>/mem` (`hcr_reader.c`, build `160402012`) + `royalesim` look-ahead 26 ticks + `TokenPolicy` + `Lane Guard`.
- **Armazenamento:** `checkpoints/` (231,1 MB — apenas `gs_live.orig.pt` 77 MB e `gs_live.pt` 154 MB; pesos de Hog 2.6 ausentes), `tmp/rl/` (1,23 GB Giant Sparky), `data/vod/tracks/` (108 JSONLs, 1,19 GB), `tmp/apk/` (5 APKs, 974 MB), `reports/` (66 arquivos), `calibration/` (70 cenários) `[VERIFICADO]`.

### 5.2 Tecnologias
- Python `3.12.0`, C POSIX x86_64 (`hcr_reader`, 10.208 B), PowerShell (`run.ps1`, `studio.ps1`), `torch 2.15.0+cpu`, `numpy 2.4.6`, `opencv-python`, `PyQt6`, `ultralytics`, `av`, `pytest 9.2.0`; `onnxruntime` e `loguru` importados mas omitidos de `pyproject.toml:16-32`. Zero Frida; Win32 `PrintWindow` (~4,23 ms `[DOCUMENTADO]`) no Studio `[VERIFICADO]`.

### 5.3 Algoritmos
- **Simulador Gen 2 (`sim/engine.py:2099-2280`, `pathfind.py:46-147`):** 7 fases inteiras 50 ms + Dijkstra cacheado `18×32` (custos 10/14) `[VERIFICADO]`.
- **PPO CNN 20,2M (`sim/train_ppo.py:61-656`):** 3 convs `(8→32→64→64)` → `Flatten(36864)` → **`Linear(36992→512)` (93,7% dos parâmetros)** → `policy(2321)+value(1)`; BC → `--value-warmup` → PPO mascarado com GAE (`0.997/0.95`), `target_kl=0.02`, âncora KL congelada, seleção minimax, liga preservando snapshot `[0]` e `rl_supervisor.py` com rollback por `Rung` `[VERIFICADO]`.
- **Transformer `TokenPolicy` + AWR + `SearchAgent` (`sim/model_tokens.py`, `train_tokens.py`, `search_agent.py`):** Encoder 4L/6H `d=192` sobre tokens de entidade + mão + `opp_seen`/`opp_last`, ponteiro na mão, tile condicionado à carta, treino BC/AWR; busca 3 s com oponente imóvel `[VERIFICADO]`.
- **Online Learning & Regras:** `ExperienceBook` (bandit contextual `mean*n/(n+K)`, 29 buckets, 311 matchups), regras táticas `policy.py` (Hog 2.6) e `giant_sparky.py` (671L), PPO online pós-partida (`rl_policy.py:372-558`, 2 épocas, `clip=0.15`, `anchor_coef=0.10`) `[VERIFICADO]`.

### 5.4 Funcionalidades Comprovadas
- **110 arquivos de teste / 931 funções `def test_`** (3 `xfail` ativos) `[VERIFICADO]`.
- **Baseline Giant Sparky (`reports/baseline/gs_v2_ppo_best_seed9000.json`, n=60, seed 9000):** `70,0%` vs `brain` (Wilson `[57,5%–80,1%]`), `81,7%` vs `meta`, `100%` vs `simple` (mas veja bug de 4 coroas abaixo); `gs_v2_clone.pt` atingiu `val_accuracy=0.7965` `[VERIFICADO]`.
- **Hog 2.6 em JSONs (sem `.pt` em disco):** `fixed_cont_6106112.pt` `93,3%` vs `brain` / `86,7%` vs `meta`; `exploit_pilot_best.json` diagnosticou `TILE_CONCENTRATION: 32%` em `(9,31)` `[VERIFICADO]`.
- Calibração diferencial contra jogo real (`calibration/differential_report.json`): `status="UNMEASURED"`, `real_measurements=0` `[VERIFICADO]`.

### 5.5 Funcionalidades Incompletas ou Ausentes
- Pesos ausentes em disco: `tmp/yolo/*` (visão YOLO local não roda), todos os `.pt` de Hog 2.6 (incluindo default de `run.ps1:70`), `data/il_rows/`, `data/rs_rows/`, `.venvs/buildabot` e `.venvs/royalegym` `[VERIFICADO]`.
- `docs/INITIAL_AUDIT.md` incompleto (interrompido em §9) `[VERIFICADO]`.
- `mask_from_live()` (`rl_policy.py:177-193`) nunca habilita os 16 slots de habilidade; visão ao vivo não lê HP de tropas nem da King Tower `[VERIFICADO]`.

### 5.6 Limitações e Bugs Verificados
1. **BUG CRÍTICO — Contagem de 4 coroas (`sim/match.py:799-802`):** `crowns_for()` soma `princess_down + (2 if king_down else 0)`, produzindo **4 coroas** (provado em `reports/eval_gs_v2_ppo_best.json:19` `"crowns_for": 4` e `gs_v2_ppo_best_seed9000.json:63` com média `183/60 = 3,05`), corrompendo o reward `crown_for * 3.0` do PPO `[VERIFICADO]`.
2. **BUG — Default perigoso nas edições locais (`scripts/emulator.py:14-17,45-46`):** reverteu `DEFAULT_SERIAL`/`DEFAULT_INSTANCE` para `127.0.0.1:7555` / `"Android Device"` (instância de Clash of Clans segundo o próprio docstring) `[VERIFICADO]`.
3. **Anti-padrão de alto risco — PPO online sem validação (`rl_policy.py:372-558`):** sobrescreve `gs_live.pt` após **1 única partida ao vivo** sob visão sem HP de tropas/King e sem portão held-out `[VERIFICADO]`.
4. **Bugs adicionais:** `SpriteHarvester` morto sob `--vision yolo` (`bbox=(0,0,0,0)` em `scripts/cr_bot.py:525-534`); `hog_share` desalinhado entre `evaluate_pilot.py`, `train_ppo.py` e `rl_supervisor.py`; deadlock de chargers e `ALLY_STEERING=False` no `sim/`; arquitetura PPO CNN perde identidade de unidade e desperdiça 93,7% dos pesos na FC (`36992→512`); simulador lento (~9 s/partida em 1 CPU `[DOCUMENTADO]`); `hcr_reader.c` exige ADB Root e offsets do build `160402012` (não-compliant) `[VERIFICADO]`.

### 5.7 Pontos Fortes
- Excelente harness anti-colapso de RL (`rl_supervisor.py`, `exploit_probe.py`, Wilson CI em seeds isoladas `8000`/`9000`), arquitetura limpa `TokenPolicy`, e utilitários pragmáticos legais (`PrintWindow` 4 ms, `TowerHpFilter`, `Tapper` persistente, `OpponentModel`/`EnemyEconomy`) `[VERIFICADO]`.

### 5.8 Pontos Fracos
- Código fragmentado em 3 gerações incompatíveis + reescrita destrutiva no `origin/main`; simulador próprio não validado contra o jogo real e com bug grave de coroas; CNN obsoleta de 20,2M params; risco de colapso no PPO online in-place `[VERIFICADO]`.

### 5.9 Possibilidades de Evolução
- Não evoluir `sim/` próprio nem o leitor `/proc/<pid>/mem`; migrar os conceitos de supervisão/estabilização de RL e `TokenPolicy` para um motor tick-exact (`crforge`) com promoção estritamente governada `[HIPÓTESE]`.

### 5.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. `sim/model_tokens.py` (`TokenPolicy`: tokens de entidade + ponteiro na mão + tile condicionado à carta) `[VERIFICADO]`.
2. `scripts/rl_supervisor.py` + `scripts/exploit_probe.py` (detecção de `TILE_CONCENTRATION` e rollback comportamental) `[VERIFICADO]`.
3. `scripts/studio/capture.py` (Win32 `PrintWindow` ~4 ms) + `scripts/tower_hp.py` (`TowerHpFilter`) → referências para `aegiscr.capture`/`aegiscr.vision` `[VERIFICADO]`.
4. **Lição negativa obrigatória:** jamais permitir atualização de pesos ao vivo após 1 partida (como `gs_live.pt`) e testar invariantes de domínio (`crowns ∈ {0,1,2,3}`) no CI `[VERIFICADO]`.

---

## 6. `KataCR`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\KataCR` | **Git:** sujo, `master` @ `36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8` (`0/0` vs `origin/master`), **14 arquivos modificados (+649/-107) + `run_katacr.bat` untracked** + gitignored `tests/test_windows_smoke.py`, `runs/` (`501,20 MiB`) e `logs/` (`59,55 MiB`), preservado intacto `[VERIFICADO]`.

### 6.1 Arquitetura
- **Propósito:** Agente não-embarcado (visão computacional pura + Offline RL por modelagem sequencial) especializado no deck **Hog 2.6** vs **Golem AI**, portado localmente para **Windows + MuMu 12 + ONNX DirectML + JAX CPU + PT-BR** (`run_katacr.bat:1-19`, `katacr/` com 110 `.py` / 17.085 LOC) `[VERIFICADO]`.
- **Pipeline runtime:** `ScreenCapture` (ADB raw RGBA assíncrono / Win32 `mss` / V4L2) → `VisualFusion` (`part1` 97×48 timer PaddleOCR; `part2` 576×896 `ComboDetector` + `CRBYTETracker`; `part3` 600×200 `CardClassifier`×5 + PaddleOCR elixir) → `SARBuilder` (`StateBuilder` + `ActionBuilder` + `RewardBuilder`) → `Evaluator` (`StARformer_3L`, janela `n_step=50`) → `InteractEnv.step()` (`tap_pair` via `_PersistentAdbShell`) `[VERIFICADO]`.
- **Armazenamento em disco:** `runs/` (`525.545.988 B`, 6 arq.: `detector1/2_v0.7.13.{pt,onnx,names.json}` = 150 classes únicas), `logs/` (`62.442.213 B`, 61 arq.: checkpoints Orbax `CardClassifier` ep10, `ElixirClassifier` ep10, `StARformer_3L` ep3 + `tfboard`, 4 sessões em `logs/interaction/`, 7 PNGs de debug). Replays offline em `.npy.xz` `[VERIFICADO]`.

### 6.2 Tecnologias
- **Python 3.11** + **stack triplo simultâneo:** (1) PyTorch `2.2.2` / Ultralytics `8.1.24` (localmente `onnxruntime-directml` em `combo_detect.py:17-68`), (2) JAX `0.4.26` / Flax `0.8.1` / Optax `0.2.2` / Orbax `0.5.3` (localmente remap CUDA→CPU em `ckpt_manager.py:33-47`), (3) PaddlePaddle `2.6.1` / PaddleOCR `2.7.5` (com adaptações PT-BR em `paddle_ocr.py:80-140`), mais `opencv_python`, `Pillow`, `scipy`, `einops`, `mss`, `pywin32`, `imageio_ffmpeg`, `segment_anything` `[VERIFICADO]`.

### 6.3 Algoritmos
- **Visão e Tracking (`katacr/yolov8/`):** 2× `YOLOv8l` treinados do zero em `576×896` particionados por área média dos recortes SAM, usando o **truque `padding_belong` (canal 84/85)** para predizer `cls + belong` via BCE multi-label sem modificar o head (`custom_model.py:133-135`, `custom_utils.py:186-197`), fundidos por NMS `0.6` e rastreados pelo `CRBYTETracker` (`custom_trackers.py:5-184`). Classificadores Mini-ResNet em JAX (`CardClassifier` 11 classes 64×80, `ElixirClassifier` 6 classes 32×32) `[VERIFICADO]`.
- **Dataset sintético (`build_dataset/generator.py`, `segment.py`):** segmentação RGBA com **SAM `vit_h`** (4.431 segmentos `[DOCUMENTADO]`) + composição on-the-fly em **4 camadas** (solo/feitiços, tropas/torres, aéreo, barras/clocks/emotes) com máscara de oclusão, mapa espacial dinâmico e filtros de cor para buffs (freeze/rage/poison/clone) `[VERIFICADO]`.
- **Política (`policy/offline/starformer.py`, `dt.py`, `dataset.py`):** **Return-Conditioned Offline RL / Imitation Learning** (`StARformer_3L`, **14,93M params**, 6 blocos StAR com atenção local 153 tokens + global `3*N` tokens, arena `32×18` embutindo recortes brutos **`24×8` grayscale** de `bar1`/`bar2` sem OCR de HP de tropas). Treinado 100% por Cross-Entropy sobre 4 cabeças independentes `(select, y, x, delay∈[0..20])` com RTG não-descontado, reamostragem decrescente `1/(Δ+1)`, `lr_flip` e `card_shuffle`; **zero RL online / zero PPO / zero heurísticas táticas** (`eval.py:247-257` aplica apenas 4 travas: `empty`, elixir, `elixir==10 => delay=0`, `delay<=8`) `[VERIFICADO]`.

### 6.4 Funcionalidades Comprovadas
- **Execução end-to-end no Windows verificada (`logs/interaction/*.csv`, 21/11/2026):** 3 partidas reais completas com `StARformer_3L` ep3 (`survival_time = 159s / 179s / 151s`, `total_reward = -3.9411 / -0.7346 / -3.9397`, média `-2.87`, 0 vitórias — coerente com a distribuição upstream `-4.7 ± 3.1`) `[VERIFICADO]`.
- **Métricas documentadas upstream (`UPDATE_LOGS.md`, `README_en.md`):** `[DOCUMENTADO]`
  - YOLOv8l dual (150 classes): **`v0.7.11`** atingiu `P=0.899, R=0.796, AP@50=0.846, mAP=0.672` (`UPDATE_LOGS.md:239`); **`v0.7.12`** atingiu `P=0.890, R=0.797, AP@50=0.843, mAP=0.676` (`UPDATE_LOGS.md:245`) *(harmonizado conforme `MASTER_CONTRACT.md`)*.
  - Latência Linux RTX 4060 Laptop: `240 ms` percepção + `120 ms` decisão.
  - Avaliação 20 partidas vs Golem AI: `StARformer_3L_step50` ep3 = `-4.7 ± 3.1` (melhor), `DT_4L` = `-5.7 ± 2.5`, `no_delay_2L` = `-7.5 ± 0.8`.
  - **Discrepância verificada:** `README_en.md:22` traduz erroneamente `12个获胜对局` (`README.md:22`, "12 partidas vencidas") como *"12 Consecutive Wins"* `[VERIFICADO]`.

### 6.5 Funcionalidades Incompletas ou Ausentes
- **0 testes automatizados no upstream** (apenas 1 smoke test local `tests/test_windows_smoke.py` em frame preto) `[VERIFICADO]`.
- PPO online (`UPDATE_LOGS.md:3`) **nunca implementado**; 6 de 7 grupos de estado em `state_list.py` abandonados (`num_state_classes=1`); `CardClassifier` preso às 11 classes do Hog 2.6; módulos legados mortos (`detection/` YOLOv5 JAX, `ocr_text/crnn_model.py`, `dataset_redis.py`); `eval_all_unit.py`/`eval_no_delay.py` sem port Windows `[VERIFICADO]`.

### 6.6 Limitações e Bugs Verificados
1. **Gargalo crítico — OCR incondicional na arena inteira todo frame (`state_builder.py:206`):** `StateBuilder._find_text_info` executa `self.ocr(self.img)` (576×896) mesmo com `deploy_history` vazio (~150–250 ms/frame desperdiçados em CPU) `[VERIFICADO]`.
2. **Ações fantasma no histórico e CSV (`eval.py:257-266` + `interact_env.py:126-129`):** quando `delay > max_delay` (8), nada é tocado, mas `eval.py` incrementa `use_actions` (inflando para `178` em 151 s!) e grava a ação fantasma no contexto autorregressivo `_add_sart` `[VERIFICADO]`.
3. **Bugs em `RewardBuilder` (`reward_builder.py:83-84,150`):** `frame[i] = self.frame_count` sobrescreve toda a linha `(2,)` em vez de `frame[i,j]`; além disso, o retorno precoce local `hp_ocr_interval=8` pula detecção de destruição de torres e penalidade de overflow de elixir em 7/8 dos frames, distorcendo `now_rtg` `[VERIFICADO]`.
4. **Treinamento:** todos os 5 modelos de política inicializam `grads=variables['params']` e esquecem `zeros_grads(state)` (`starformer.py:275`, `dt.py:240`, etc.); amostragem estocástica reutiliza o mesmo `rng` nas 4 cabeças (`starformer.py:332-336`) `[VERIFICADO]`.
5. **Gargalos estruturais:** 2× `YOLOv8l` em série (334 MiB FP32 ONNX — associados a crashes `WHEA-18` na RX 580 `[DOCUMENTADO]`), 3 frameworks de DL simultâneos na RAM, `StARformer_3L` rodando em JAX CPU no Windows, e `subprocess.run("adb exec-out screencap")` por frame `[VERIFICADO]`.

### 6.7 Pontos Fortes
- Melhor pipeline de **geração de dados sintéticos em camadas com SAM** (84,3%–84,6% AP@50 em 150 classes `[DOCUMENTADO]`), truque elegante `padding_belong` no YOLO, `CRBYTETracker` + estabilização temporal + memória de offset barra→corpo (`StateBuilder`), formulação `delay` + reamostragem $1/(1+\Delta)$ e transporte ADB persistente/`tap_pair` `[VERIFICADO]`.

### 6.8 Pontos Fracos
- Overfitting extremo (1 deck vs 1 bot, média negativa `-4.7 ± 3.1`), BC puro sujeito a *covariate shift*, cabeças `(select, x, y, delay)` fatoradas independentemente sem action masking nos logits, e stack inviavelmente pesada de 3 frameworks `[VERIFICADO]`.

### 6.9 Possibilidades de Evolução
- Cortar o OCR incondicional em `state_builder.py:206`, unificar a inferência em ONNX Runtime único (eliminando JAX/Paddle), substituir dual YOLOv8l por modelo único leve com `padding_belong`, e trocar BC puro por IL+RL com fatoração condicional e masking nos logits `[HIPÓTESE]`.

### 6.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. `build_dataset/{generator.py,generation_config.py,segment.py}` → estratégia de dataset sintético em 4 camadas + SAM para `aegiscr.training` (Estágio 0) `[VERIFICADO]`.
2. `yolov8/{custom_model.py,custom_utils.py,custom_trackers.py}` → padrão `padding_belong` (cabeça nativa de time) e `CRBYTETracker` para `aegiscr.vision` `[VERIFICADO]`.
3. `policy/perceptron/state_builder.py` → votação temporal `bel`/`cls` por `track_id` e memória de offset barra↔corpo sob oclusão `[VERIFICADO]`.
4. `policy/env/utils.py` → `_PersistentAdbShell`, `tap_pair` e perfis sem notch `[VERIFICADO]`.

---

## 7. `RoyaleBot`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\RoyaleBot` | **Git:** **inexistente** (nenhum `.git` em nenhum nível; `.venv` contém `royalesim==0.1.55`, `royalegym==0.1.31`, `royalelearn==0.5.26`, `royaleimitate==0.2.17`, `royaleviser==0.1.2`, `torch==2.15.0+cpu`, `onnxruntime-directml==1.24.4`) `[VERIFICADO]`.

### 7.1 Arquitetura
- **Propósito:** Bot end-to-end focado em **Hog 2.6** (legado `giant_sparky`), evoluído em 4 gerações locais (21–27/11/2026): (1) visão CPU/KataCR, (2) BC+PPO liga `FactoredPolicyHead` + YOLO11s v1→v3, (3) régua pareada `ghosts.py` sobre 2.937 replays reais, e (4) fusão corpo/cérebro **`play_via_crbab.py` (797L) + `start_royale_ai.ps1`** consumindo a API do CRBAB + roteador tático `_smart_act` `[VERIFICADO]`.
- **Layout:** 15 módulos Python core (`vision.py` 1.006L, `play_via_crbab.py` 797L, `train.py` 748L, `bridge.py` 733L, `ghosts.py` 371L, `adb_io.py` 347L, `live.py` 338L, `decks.py` 278L, `policy.py` 161L, `generations.py` 147L, `rhythm.py` 109L, `obs_noise.py` 86L, etc.), 8 `tools_*.py`, 6 notebooks Colab, `assets/` (`ghost_pool_hog26.jsonl` 9,64 MB), `investigation/` (8 relatórios), `tests/` (`test_ghosts.py`, `test_pipeline.py`) e `runs/` (24 subpastas, incl. `live_logs/` com 167 arquivos / 75,98 MB e `mumu_dataset/` com 2.000 pares `.jpg`/`.txt`) `[VERIFICADO]`.

### 7.2 Tecnologias
- Python `3.12.0`, `royalesim==0.1.55` (Rust/PyO3), `royalegym==0.1.31`, `royalelearn==0.5.26`, `royaleimitate==0.2.17`, `torch==2.15.0+cpu` (política), `onnxruntime-directml==1.24.4` (YOLO11s na RX 580; `side_cls_32` em CPU), `opencv-python==5.1.0.95`, `numpy==2.5.5`, `safetensors==0.8.0`, `msgspec==0.22.0`, `pyarrow`, `mss`, `pywin32`, `pytest==9.2.0` `[VERIFICADO]`.

### 7.3 Algoritmos
- **Política neural (`policy.json`, `actor.safetensors`):** CNN compacta de exatamente **509.021 parâmetros** (`64` canais, 4 blocos ResNet `stride=2`, `coord_conv`, `frame_stack=1`, entrada `spatial (20,32,18)` + `card_ids (2,32,18)` + `vector (2513)` → cabeça fatorada `2.305` ações) `[VERIFICADO]`.
- **Treino (`train.py`, `generations.py`, `rhythm.py`, `obs_noise.py`):** BC (`royaleimitate`, 5.000 jogos Hog 2.6, 4.319.988 linhas, **4 épocas**, `best_val_nll=0.611714` em `spec.json`) → PPO com dual-clip `3.0`, `reference_kl` ao clone (`budget=0.12`) + `demo_bc` (150 jogos humanos), `ClashAIShapingReward` (`w_solv=0.03, w_tower=0.25, gamma=0.995`), `NoisySpatialObsBuilder`, liga PFSP contra 20 decks meta, **travas de ritmo (`rhythm.py`)** e promoção exclusivamente via `ghosts.paired_delta == PASS` (bootstrap clusterizado 10k por `tag`, `crowns_at_script_end`) `[VERIFICADO]`.
- **Inferência e Visão:** decodificação 2 estágios Top-3 (`policy.py:86-161`); no modo `play_via_crbab.py:321-515`, roteador heurístico `_smart_act` + `OpponentCounterTracker` decide slots/feitiços críticos (pre-Log Barrel, Fireball letal `<=205`, Cannon vs win-con, Musketeer vs aéreo, contra-ataque Hog na lane de sobrevivente) delegando posicionamento à rede; visão `YOLO11s v3` (267 classes DirectML `enable_mem_pattern=False, ORT_SEQUENTIAL`) + `Side-32` (`val_acc=0.9765` `[VERIFICADO]` em `side_cls_32.meta.json`) `[VERIFICADO]`.

### 7.4 Funcionalidades Comprovadas
- **`tests/test_ghosts.py`:** `20 passed, 5 deselected in 1.82s` em execução read-only (`-m "not slow"`) `[VERIFICADO]`.
- **Avaliação pareada em 300 ghosts heldout (`runs/ghost_eval/*.jsonl`, recalculado em código):** `league_hog26_g1` = **`0.560`** (`140V/56E/104D`, `+10.3 pp` vs clone `PASS`) > `ppo_hog26_v3_noisy` = `0.515` > `human_clone_hog26_v3_noisy` = `0.457` > `league_hog26_g2` = `0.442` (`-1.5 pp` `INCONCLUSIVE`) `[VERIFICADO]`.
- **Resultados ao vivo verificados (grande gap sim→real):** `[VERIFICADO]`
  - Fase nativa `live.py` (`results.csv`, 15 jogos rotulados): **`0W-15L`** (IC Wilson 95%: `[0,0%, 20,4%]`).
  - Fase híbrida `play_via_crbab.py` (`76` logs `crbab_*.jsonl`, 26–27/11/2026): **`17,1 FPS`** medianos, **`pol_ms=6,9 ms`** (`p95=8,4 ms`), **1.752 jogadas** (2,7% rejeições API), **52,0% jogadas em `<=3` elixir**, placar final estimado por coroas: **2 à frente (`1-0`), 67 atrás, 7 empates** `[VERIFICADO]`.
- **Divergência do simulador (`docs/HANDOFF.md:154-155`):** 99,5% das jogadas aceitas, mas resultado do `RoyaleSim` coincide com a partida real em apenas **59,5%** (~40,5% divergência estrutural) `[DOCUMENTADO]`.

### 7.5 Funcionalidades Incompletas ou Ausentes
- Sem controle de versão `.git`; logs brutos de treino da Liga (`g1`/`g2`/PPO v3) ausentes localmente (apenas no Google Drive `[DESCONHECIDO]`); modelo `YOLO11 v4` planejado não treinado; zero suporte multi-deck fora de Hog 2.6 `[VERIFICADO]`.

### 7.6 Limitações e Bugs Verificados
1. **BUG CRÍTICO — 5 nomes de cartas quebrados em `play_via_crbab.py:241-258`:** `WINCON_CARDS`/`AIR_CARDS`/`SWARM_CARDS` comparam grafias inexistentes no catálogo `RoyaleSim`, jamais dando match: `"WallBreakers"` (≠ `"Wallbreakers"`), `"SkeletonBarrel"` (≠ `"SkeletonBalloon"`), `"FlyingMachine"` (≠ `"DartBarrell"`), `"DartGoblin"` (≠ `"BlowdartGoblin"`), `"Guards"` (≠ `"SkeletonWarriors"`) `[VERIFICADO]`.
2. **Quebra de paths pós-migração (`decks.py:6-10`, `tests/test_pipeline.py:20`):** aponta para `c:\Users\Renan\IA-Clash\{KataCR,Hasty-CR}`, quebrando `DeckCardMatcher` (7/8 cartas sem ícones), `--vision cpu/directml` e `test_pipeline.py` `[VERIFICADO]`.
3. **Assert no-op em `tests/test_pipeline.py:149`:** `assert abs(...) < 1e-6 or True` (nunca falha; e arquivo não tem funções `test_*`) `[VERIFICADO]`.
4. **Mapeamento silencioso para `"Knight"` (`decks.py:246-256`, `bridge.py:607-631`):** qualquer classe desconhecida/padding ou barra órfã vira `"Knight"` `[VERIFICADO]`.
5. **Desalinhamentos treino↔inferência:** `obs_noise.py` usa ruído i.i.d. não calibrado no YOLO v3 e omite ruído de mão/elixir; `train.py` não passa `command_delay_ticks`; `ClashAIShapingReward` usa `γ=0.995` vs PPO `γ=0.997–0.999` (quebra invariância de potencial); `bridge.py:585` gera `uid` novo todo frame sem tracking de identidade; `live.py:255-271` registra jogada antes de confirmar o tap e descarta ações no cooldown após zerar timers internos `[VERIFICADO]`.
6. **Inexatidões em docs internos:** `README.md:5,48` desatualizado ("zero DirectML", "Windows 11" vs host real Windows 10 Pro 19045); `AUDIT.md:459` afirma `deploy_ticks` sempre 15 (na verdade só vale 15 com `clock < 42 px` em `bridge.py:578,601`); `play_via_crbab.py:6` cita score não-corrigido `58.7%` e `start_royale_ai.ps1:5` cita `84%` de 25 jogos sem log local `[VERIFICADO]`.

### 7.7 Pontos Fortes
- Excelente disciplina diagnóstica pós-falha (`ghosts.py` + `crowns_at_script_end` + bootstrap clusterizado, `rhythm.py`, `generations.py`), configuração estável de DirectML na RX 580 (~20 ms sem `WHEA-18`), e arquitetura limpa de desacoplamento corpo/cérebro via HTTP (`17,1 FPS` + `6,9 ms` política) `[VERIFICADO]`.

### 7.8 Pontos Fracos
- Falha severa de transferência sim→real (56,0% ghost vs `0W-15L` nativo / maioria esmagadora de derrotas nos 76 jogos CRBAB), falta de disciplina de elixir (52% `<=3` elixir), dependência de simulador com ~40,5% de divergência e acoplamento rígido a Hog 2.6 `[VERIFICADO]`.

### 7.9 Possibilidades de Evolução
- Substituir o simulador `RoyaleSim` por `crforge` (100% conformidade), modelar latência `command_delay_ticks` e ruído correlacionado temporalmente no treino, substituir a CNN sem memória (`frame_stack=1`) por Transformer de entidades com contrato único de catálogo validado por testes `[HIPÓTESE]`.

### 7.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. `ghosts.py` (`crowns_at_script_end`, split CRC32, bootstrap clusterizado por `tag`, `MIN_ENTRIES=20`) → `aegiscr.eval` (Regime 3) `[VERIFICADO]`.
2. `rhythm.py` + `generations.py` → guardrails anti-deriva comportamental e promoção condicional em `aegiscr.learning` `[VERIFICADO]`.
3. `vision.py:735-739` (`enable_mem_pattern=False`, `ORT_SEQUENTIAL`, `Side-32` CPU) → recipe operacional de DirectML para a RX 580 em `aegiscr.vision` `[VERIFICADO]`.
4. `TowerMaxTracker` (`play_via_crbab.py:66-91`) → inspiração para calibração dinâmica de HP de torres `[VERIFICADO]`.

---

## 8. `RoyaleGym`

- **Caminho:** `C:\Users\Renan\IA-Clash\Referencias\RoyaleGym` | **Git:** limpo, shallow clone, **único repo atualizado com segurança via `git merge --ff-only origin/main`**: `bb41464 -> 9495447` (3 commits docs-only tocando 6 `.md`, +20/-18 linhas) `[VERIFICADO]`.

### 8.1 Arquitetura
- **Propósito:** Camada modular de ambientes de RL (`royalegym 0.1.31`, MIT) em Python (Gymnasium + PettingZoo + Self-Play vetorizado) sobre o motor externo em Rust **`RoyaleSim`** (PyO3), integrando a família de 5 pacotes `RoyaleSim` / `RoyaleGym` / `RoyaleLearn` / `RoyaleImitate` / `RoyaleViser` `[VERIFICADO]`.
- **Layout:** **17 módulos Python (17.670 LOC)** sob `royalegym/` (`protocol.py`, `rust_engine.py`, `mock_engine.py`, `env.py`, `obs.py` 4.578L, `action.py`, `reward.py`, `done_condition.py`, `state_mutator.py`, `opponents.py`, `selfplay.py`, `evaluate.py`, `landing.py`, `replay.py`, `render.py`, `viser.py`), 9 exemplos, **112 `test_*.py` (1.127 funções `def test_`)**, 2 ferramentas e docs MkDocs `[VERIFICADO]`.
- **Armazenamento:** sem checkpoints/datasets versionados; implementa traces `.msgpack` (~1,6 MB/partida com `state_hash` u64 e gravação atômica `.part`+`os.replace`), bancos de snapshots `"royalegym.snapshots"` v1 (estado + `ObsBuilder.save_memory()`), pool JSON (`PoolFile`), replay HTML5 standalone (`render.py`) e publisher UDP `msgpack` (`viser.py`, porta 9870) `[VERIFICADO]`.

### 8.2 Tecnologias
- Python `>=3.12` (PEP 561 `py.typed`), `numpy>=2.0`, `gymnasium>=1.3,<2.0`, `pettingzoo>=1.27,<2.0`, `msgspec>=0.19`; extras `[sim]` `royalesim>=0.1.54` (instalado localmente em `RoyaleBot/.venv` como `0.1.55`, ausente do Python do sistema `[VERIFICADO]`), `[learn]` `royalelearn>=0.5.26`, `[imitate]` `royaleimitate>=0.2.17`, `[viser]` `royaleviser>=0.1.2`, `[train]` `sb3-contrib>=2.3`, `[dev]` `pytest`, `hypothesis`, `ruff` `[VERIFICADO]`.

### 8.3 Algoritmos
- **Oráculo independente de máscara legal (`action.py:132-1297`):** `PlacementOracle` recalcula em NumPy separado do motor com regras de célula fechada (invariante a 180°), memoização (`GRID_CACHE_SIZE=64`), `BUILDING_TAP_ARMS` (`taps_where_the_building_stays`) e mapa `ui_buttons` (`1080×1920`, `L839-856`) `[VERIFICADO]`.
- **Contagem exata de elixir e memória (`protocol.py:1852-2022`, `obs.py:586-1238`):** `ElixirLaw` usa `lcm(regen_1x, regen_2x)` em unidades finas exatas; `MatchMemory` rastreia elixir inimigo, produtores (`IncomeLaw`), habilidades e `command_delay`, marcando `exact=False` sem corrigir silenciosamente `[VERIFICADO]`.
- **Invariância de assento sem drift FP (`obs.py:34-46,2814-2852,4117-4518`):** acumulação inteira antes de divisão única para `float32`; ordenação canônica `entity_row_key` / `spell_row_key` (`SpatialObsBuilder` 20 canais base + vetor `12n+43`; `EntityListObsBuilder` 96 entidades + 16 feitiços) `[VERIFICADO]`.
- **Recompensa exata, Liga e Estatística:** `ElixirTradeReward` usando `fractions.Fraction` (antisimetria exata `blue == -red`, `reward.py:161-289`); `OpponentPool` com PFSP (`hard`/`variance`/`linear`) + Elo (`selfplay.py:107-246`); `evaluate()` pareado nos dois assentos com **intervalo de Wilson** sem `scipy` (`evaluate.py:163-346`) `[VERIFICADO]`.
- **Oponentes e Mock:** 6 bots simples (`Noop`, `RandomLegal`, `FirstAffordable`, `Defend`, `Push`, `Patient` lendo apenas `mask_planes`) e `MockEngine` puro Python inteiro (16 cartas, PCG32) `[VERIFICADO]`.

### 8.4 Funcionalidades Comprovadas
- **112 arquivos `test_*.py` / 1.127 funções `def test_`** (incluindo `hypothesis`, paridade máscara↔motor, invariância 180° e determinismo cross-processo); CI exige compilação real do `royalesim` (impedindo "skip-to-green") `[VERIFICADO]`.
- **Documentado (`[DOCUMENTADO]`):** CI `1028 passed, 9 skipped, 1 xfailed` (Ubuntu 24.04); `RustEngine` `~25k ticks/s` core (`~826–957 env.step/s` Python completo); fidelidade `RoyaleSim 0.1.10` em 67 gravações privadas (76 cartas básicas + 1 herói, sem evoluções/campeões): `98,8%` pos / `99,3%` HP (em contraste com os ~40,5% de divergência no resultado final observados no `RoyaleBot` em 200 ghosts) `[DOCUMENTADO]`.

### 8.5 Funcionalidades Incompletas ou Ausentes
- **Não contém** motor Rust (`RoyaleSim`), treinador PPO (`RoyaleLearn`), clonador (`RoyaleImitate`), políticas neurais ou qualquer ponte para o jogo real ao vivo `[VERIFICADO]`.
- Sem medição pública de fidelidade para evoluções e campeões; `MockEngine()` falha fora de um ambiente com `royalesim` ou checkout irmão `../RoyaleSim/data/` (`protocol.py:71-95`) `[VERIFICADO]`.

### 8.6 Limitações e Bugs Verificados
1. **BUG CRÍTICO — Vazamento de fog-of-war em unidades invisíveis/ocultas (`obs.py:2836-2850,4464-4510`):** `entity_channels()` e `EntityListObsBuilder.build()` expõem entidades inimigas com `STATUS_INVISIBLE` (Royal Ghost / Archer Queen sob cloak) e `STATUS_HIDDEN` (Tesla subterrânea). Além disso, `obs.py:14-17` afirma incorretamente que os builders não leem `status_flags`, contradizendo `status_channels()` (`obs.py:2962-3024`) `[VERIFICADO]`.
2. **Stun quase invisível em `decision_ms=500`:** Zap (10 ticks) aparece em no máximo 1 frame com valor `<=0.10` (`obs.py:96-110`) `[VERIFICADO]`.
3. **Gargalo Python/JSON:** `RustEngine.state()` serializa JSON no Rust e decodifica via `msgspec` todo step (`rust_engine.py:1234-1244`), derrubando throughput de ~25k ticks/s para ~826–957 env.step/s (3×–6× abaixo do zero-copy de `crforge`) `[VERIFICADO]` / `[DOCUMENTADO]`.
4. Quebra frequente de bancos de snapshots entre patches `0.1.56 -> 0.1.57 -> 0.1.58` e `seat_gap` estrutural exigindo pareamento `[VERIFICADO]`.

### 8.7 Pontos Fortes
- Engenharia de abstrações RL de altíssimo nível (5 ABCs limpas, separação `Termination` vs `Truncation`, proveniência criptográfica `build_digest`, `PlacementOracle` exaustivamente testado, `ElixirLaw` exato, `StateMutator` com annealing, `evaluate` pareado com Wilson CI) e instalação plug-and-play via wheel PyPI `[VERIFICADO]`.

### 8.8 Pontos Fracos
- Throughput Python/JSON inferior ao `crforge`, fidelidade não-100% e não auditável publicamente (~40,5% divergência de desfecho nos ghosts), vazamento de stealth/invisibilidade na observação e zero suporte a visão/live `[VERIFICADO]`.

### 8.9 Possibilidades de Evolução
- Corrigir o filtro de `STATUS_INVISIBLE`/`STATUS_HIDDEN` no adaptador `RoyaleSimAdapter` do `AegisCR` e manter o motor Rust apenas como backend secundário de prototipagem rápida sem dependência de assets manuais `[HIPÓTESE]`.

### 8.10 Componentes que Merecem Ser Estudados para o `AegisCR`
1. Separação limpa das 5 ABCs (`ObsBuilder`, `ActionParser`, `RewardFunction`, `DoneCondition`, `StateMutator`) + `EnvFactory` + `autoreset_seed_fn` `[VERIFICADO]`.
2. `PlacementOracle` + `BUILDING_TAP_ARMS` + `ui_buttons` (`action.py:839-856`) → `LegalPlacementMask` `[VERIFICADO]`.
3. `ElixirLaw` + `MatchMemory` + `ElixirTradeReward` (`Fraction` exato) + `evaluate()` (Wilson CI pareado) + `OpponentPool` (PFSP/Elo) `[VERIFICADO]`.

---

## 9. Artefatos Standalone em `Referencias/`

### 9.1 `Referencias/runs/live_logs/` (8 arquivos `.jsonl`, `2026-11-21 23:47` a `2026-11-22 01:05`) `[VERIFICADO]`
- **Origem:** Gerados antes da correção de CWD (`RoyaleBot/docs/ENGINEERING_LOG.md:152`, Erro #19), rodando `RoyaleBot/live.py` com `--vision cpu` legado; nenhum dos 8 arquivos é duplicado em `RoyaleBot/runs/live_logs/` `[VERIFICADO]`.
- **Diagnóstico empírico dos 8 logs:**
  - **4 falsos positivos de menu/pós-jogo** (`elixir=0.19`, 0 jogadas, `legal=1`), incluindo `match_hog_2_6_20261121_235612.jsonl` travado por **346,48 s (5m46s)** alucinando `enemy_plays=483` em tela parada `[VERIFICADO]`.
  - **4 partidas reais** (`90` jogadas totais: **0 Fireball**, `2` Musketeer, `3` Cannon; ciclo `170–196 ms` com picos `>1.000 ms` no ADB screencap; `pol_ms` `6,7–14,6 ms`; todas terminando com `own_hp=[1.0, 0.0, 0.0]` e picos de `own_king` em `0.19–0.21` — derrotas rápidas `[HIPÓTESE]`), além de `enemy_plays` inflados (`296`, `330`, `342`) por flicker de detecção e `enemy_hp` corrompido pelo banner "VS" em `t=0` `[VERIFICADO]`.
- **Valor para o `AegisCR`:** Fornecem casos de regressão concretos para o `ScreenStateGate` (nunca entrar em batalha no menu), `OpponentPlayDetector` (deduplicação rígida contra `enemy_plays=483`) e proteção de banners de abertura `[VERIFICADO]`.

### 9.2 `Referencias/start_royale_ai.ps1` (58 linhas, `2.458 B`, `2026-11-26`) `[VERIFICADO]`
- **Arquitetura:** Orquestrador PowerShell que sobe o CRBAB em background (`main.py --deck hog26 --external --unit-detector yolo11 --gpu --collect-frames` usando `.venv` direto para preservar `onnxruntime-directml`), aguarda `GET http://127.0.0.1:8000/api/status`, envia `POST /api/start`, executa `RoyaleBot/play_via_crbab.py --model league_hog26_g1 --no-defend --threat-gate 0.25 --decide-ms 500 --cpu-threads 1` em foreground (evitando contenda OpenMP↔DirectML), e para o corpo no bloco `finally` `[VERIFICADO]`.
- **Defeito verificado:** **Todos os 4 caminhos absolutos (`L14, L21, L24, L25`) estão quebrados** após mover os projetos para `Referencias/` (`Test-Path == False`), e o cabeçalho (`L5`) cita `"84% pro ghost WR"` sem log local correspondente `[VERIFICADO]`.

### 9.3 Os 6 Pacotes `.zip` Standalone na Raiz de `Referencias/` `[VERIFICADO]`
Inspecionados 100% em memória via `zipfile` + `SHA-256` (zero extração): **todos os 6 são backups 100% byte-idênticos** dos artefatos já descompactados em `RoyaleBot/runs/*`:

| Pacote `.zip` | Tamanho | Entradas e Metadados Verificados | Paridade SHA-256 |
|---|---:|---|---|
| `league_hog26_g1.zip` | 1,89 MB | 3 arqs (`actor.safetensors` `232a0e2a...`, 509.021 params, `NoisySpatialObsBuilder`, `145` cartas, `2305` ações) | 100% idêntico a `RoyaleBot/runs/league_hog26_g1/*` `[VERIFICADO]` |
| `league_hog26_g2.zip` | 1,89 MB | 3 arqs (`actor.safetensors` `e8b90ca9...`, 2M steps parado por `rhythm.py`; JSONs idênticos ao `g1`) | 100% idêntico a `RoyaleBot/runs/league_hog26_g2/*` `[VERIFICADO]` |
| `royalebot_hog26_v3.zip` | 8,01 MB | 8 arqs (`human_clone_hog26_v3` 4 épocas `best_val_nll=0.611714`, `probe.safetensors` 27,86 MB + `ppo_hog26_v3`, ambos `SpatialObsBuilder` limpo) | 100% idêntico a `RoyaleBot/runs/{human_clone,ppo}_hog26_v3/*` `[VERIFICADO]` |
| `royalebot_yolo11_vision.zip` | 33,87 MB | 4 arqs (`yolo11s_cr.onnx` v1 201 classes KataCR + `side_cls_32.onnx` `val_acc=0.9765`) | 100% idêntico a `RoyaleBot/runs/yolo11_vision/*` `[VERIFICADO]` |
| `royalebot_yolo11_v2.zip` | 32,79 MB | 2 arqs (`yolo11s_cr.onnx` v2 208 classes sintético reprovado, sem classes UI/torres/barras) | 100% idêntico a `RoyaleBot/runs/yolo11_v2/yolo11s_cr.*` `[VERIFICADO]` |
| `royalebot_yolo11_v3.zip` | 32,83 MB | 2 arqs (`yolo11s_cr.onnx` v3 267 classes KataCR + cartas novas; reutiliza `side_cls_32` v1 na pasta) | 100% idêntico a `RoyaleBot/runs/yolo11_v3/yolo11s_cr.*` `[VERIFICADO]` |
