# Proposta de Arquitetura Técnica — Projeto `AegisCR` (Etapa 4)

> **Identidade:** `AegisCR` — Agente Autônomo Modular de Visão Computacional, Compreensão de Estado, Adaptação e Decisão Estratégica para Clash Royale.
> **Escopo deste documento:** Especificação arquitetural completa (Etapa 4) de um sistema **100% independente** dos projetos de referência em `Referencias/`, desenhado a partir das lições verificadas em código nas auditorias técnicas dos 8 sistemas de referência (`ClashAI`, `ClashRoyaleBuildABot`, `cr-memory-reader`, `crforge`, `Hasty-CR`, `KataCR`, `RoyaleGym`, `RoyaleBot`).
> **Fronteira de Conformidade (Inviolável):** Em produção e avaliação ao vivo, toda percepção do `AegisCR` ocorre **exclusivamente por visão computacional sobre captura de tela/stream** em ambientes autorizados (emulador/replay/laboratório de pesquisa), combinada a **simulação determinística offline** para treinamento e validação. **Zero** leitura de memória de processo (`/proc/<pid>/mem`), **zero** Frida, **zero** hooking de cliente e **zero** técnicas de evasão/bypass de anti-cheat.
> **Convenção de Evidência:** `[VERIFICADO]` (confirmado diretamente em código, testes, logs ou artefatos auditados), `[DOCUMENTADO]` (presente apenas em README/docs dos repositórios de referência, sem confirmação executável local), `[HIPÓTESE]` (inferência técnica ou projeção de engenharia), `[DESCONHECIDO]` (informação não disponível nas referências).

---

## 1. Visão Geral, Princípios de Design e Restrições de Hardware

### 1.1 Princípios Estruturantes
1. **Contrato Canônico Único (`MatchState` v1) entre Simulação e Tempo Real:** O principal vetor de colapso sim-to-real observado na auditoria (`RoyaleBot`: `0.560` de score corrigido em 300 ghosts `IL_Replay` vs `0W-15L` em `results.csv` e `2/76` partidas à frente em coroas em `crbab_*.jsonl` `[VERIFICADO]`) decorre da divergência estrutural entre o estado limpo consumido no treino e o estado ruidoso/atrasado consumido ao vivo. No `AegisCR`, tanto o adaptador de simulador (`aegiscr.sim`) quanto o pipeline visual (`aegiscr.vision`) emitem exatamente o mesmo contrato `MatchState`, incluindo metadados explícitos de incerteza e latência (`conf`, `hp_known`, `side_probs`, `age_ms`, `deploy_remaining_s`).
2. **Separação Estrita de Informação Pública (Fog-of-War):** Nenhum módulo de decisão recebe mão oculta, elixir real ou unidades invisíveis do adversário. Toda inferência sobre o oponente nasce exclusivamente de eventos publicamente observáveis (spawns, feitiços, custos de carta, relógio), reproduzindo o isolamento verificado em `crforge` (`SeatView`/`require_fair()` `[VERIFICADO]`) e `ClashAI` (`PublicObserver` `[VERIFICADO]`), e corrigindo explicitamente o vazamento de `STATUS_INVISIBLE`/`STATUS_HIDDEN` verificado em `RoyaleGym/royalegym/obs.py:2836-2850,4464-4510` `[VERIFICADO]`.
3. **Zero Fallback Silencioso e Falha Explícita em Fronteiras de Confiança:** Entidades com classe incerta (`conf < τ`) são preservadas como `UNKNOWN_UNIT` com posição, velocidade e probabilidade de time; **nunca** são convertidas silenciosamente em `"Knight"` (bug verificado em `RoyaleBot/decks.py:246-256`, `RoyaleBot/bridge.py:607-631` e `ClashRoyaleBuildABot` para barras órfãs `[VERIFICADO]`). Todo identificador de carta é validado por catálogo canônico único (`CardRegistry` com hash SHA-256) na inicialização, eliminando incompatibilidades silenciosas como os 5 nomes quebrados verificados em `RoyaleBot/play_via_crbab.py:241-258` `[VERIFICADO]`.
4. **Arquitetura Híbrida Hierárquica em 3 Camadas (Neural + Especialistas + Guardrail):** Redes puras falham sob ruído visual e mudanças bruscas de distribuição (disciplina de elixir quebrada no `RoyaleBot`: `52,0%` das `1.752` jogadas feitas com `<= 3` de elixir `[VERIFICADO]`), enquanto regras rígidas não escalam para a combinatória de 120+ cartas e interações espaciais (`ClashRoyaleBuildABot` heurístico e `play_via_crbab.py` acoplado a Hog 2.6 `[VERIFICADO]`). O `AegisCR` combina contexto estratégico explícito, política Transformer agnóstica a deck (`EntityAttentionPolicy`) e especialistas táticos/guardrails auditáveis (`OffenseModule`, `DefenseModule`, `CounterAttackModule`, `SafetyShield`).
5. **Execução em Runtime Unificado ONNX (Zero Mistura de Frameworks):** Ao contrário do `KataCR` (que acopla PyTorch + JAX/Flax + PaddlePaddle no mesmo runtime `[VERIFICADO]`), a inferência local do `AegisCR` opera integralmente em **ONNX Runtime** (DirectML para visão na RX 580 + CPU para HUD e política Transformer), mantendo o consumo de VRAM/RAM sob margem segura e evitando falhas de driver (`WHEA-Logger Event ID 18` registrado com modelos pesados duplos YOLOv8l `[DOCUMENTADO]`).

### 1.2 Orçamento de Hardware e Latência (Alvo Real Verificado)

Hardware local auditado (`audit_royalebot.md` `[VERIFICADO]`):
- **SO:** Windows 10 Pro (Build 19045) `[VERIFICADO]`.
- **CPU:** AMD Ryzen 5 5500X3D (6 núcleos / 12 threads, cache L3 elevado) `[VERIFICADO]`.
- **GPU:** AMD Radeon RX 580 2048SP, 8 GB VRAM — suporte via **DirectML** (`onnxruntime-directml==1.24.4`), **sem CUDA e sem ROCm** `[VERIFICADO]`.
- **RAM / Disco:** 15,89 GB RAM (~7,79 GB livres sob carga típica); ~160 GB livres em disco (`C:` ~115,94 GB + `D:` ~44,45 GB) `[VERIFICADO]`.
- **Consequência Arquitetural:** Inferência ao vivo 100% local via ONNX Runtime (DirectML + CPU); treinamento pesado (YOLO11s, Behavioral Cloning, PPO/Liga) executado exclusivamente em **GPU CUDA na nuvem**, com promoção versionada de artefatos `.onnx` para o host local.

| Estágio do Loop ao Vivo | Pacote Canônico | Backend de Execução | Orçamento Alvo (`p95`) | Evidência Empírica de Ancoragem |
|---|---|---|---:|---|
| Captura de Frame (`576×1280` ou `540×960`) | `aegiscr.capture` | `ScrcpyH264Source` (`exec-out`) / `Win32PrintWindowSource` | `<= 6 ms` | `Win32 PrintWindow` ~`4,23 ms` em `Hasty-CR` `[DOCUMENTADO]`; `scrcpy 4.1` instalado no host `[VERIFICADO]` |
| *Fast HUD Path* (Cartas, Elixir, Timer, HP Torres) | `aegiscr.vision` | ONNX Runtime CPU (Ryzen 5 5500X3D, threads dedicadas) | `<= 10 ms` | `CRBAB` ONNX CPU total `~29,7 ms` incluindo detector de arena (`card_embedder` `4,93 ms`, OCRs `< 4,5 ms`) `[VERIFICADO]` |
| *Arena Perception Path* (`YOLO11s-CR` + `SideCls-32` + `ArenaByteTracker`) | `aegiscr.vision` | ONNX Runtime DirectML (RX 580) + CPU tracking | `<= 35 ms` | Benchmark local RX 580: YOLO11s `640×640` = `32,83 ms` DirectML vs `91,49 ms` CPU `[VERIFICADO]`; `RoyaleBot` ~`20–33 ms` + `side_cls_32` `1,15 MB` `[VERIFICADO]` |
| Estado, Crença, Ledger e Análise Tática | `aegiscr.state` + `aegiscr.adaptation` | Python + NumPy / vetorizado (em paralelo ao próximo frame) | `<= 3 ms` | Custo determinístico O(N) sobre `N <= 64` entidades `[HIPÓTESE]` |
| Decisão Híbrida (`StrategicMode` + `EntityAttentionPolicy` + Especialistas + `SafetyShield`) | `aegiscr.decision` | ONNX Runtime CPU (Transformer ~2–5M params, FP32/INT8) | `<= 10 ms` | `RoyaleBot` `pol_ms` mediana `6,9 ms`, `p95 = 8,4 ms` em 14.653 frames reais no mesmo Ryzen 5 5500X3D `[VERIFICADO]` |
| Atuação & Telemetria Assíncrona | `aegiscr.runtime` + `aegiscr.learning` | Shell ADB persistente / fila assíncrona (fora do caminho crítico) | `<= 2 ms` (enqueue) | `Tapper` shell persistente (`Hasty-CR`) + fila `maxsize=1` (`CRBAB`) `[VERIFICADO]` |
| **Latência End-to-End do Ciclo de Decisão** | **Pipeline completo** | **HUD CPU em paralelo com YOLO DirectML** | **`<= 60 ms` (~16–20 Hz)** | Cadência de 20 Hz do motor real (`50 ms/tick` `[VERIFICADO]`), alinhada ao alvo de decisão a cada `200–500 ms` (`4–10` ticks) `[HIPÓTESE]` |

> **Nota sobre Latência de Jogo vs Latência de Pipeline:** Mesmo com loop `<= 60 ms`, o jogo impõe atraso estrutural de deploy de aproximadamente `1,0–1,3 s` (fila de entrada + tempo de invocação, observado em `ClashAI/pipeline/extrapolate.py` e `cr-memory-reader` `[VERIFICADO]`). O `AegisCR` trata essa latência explicitamente via **predição cinemática (dead-reckoning)** no `TacticalAnalyzer`/`DefenseModule` e reserva de recurso no `PendingActionLedger`.

---

## 2. Arquitetura de Alto Nível e Fluxo de Dados

### 2.1 Diagrama de Arquitetura Modular (`AegisCR`)

```mermaid
flowchart TD
    subgraph ENV["Ambiente Externo (Estritamente Conforme)"]
        LIVE["Stream Visual Autorizado (Emulador / Replay)"]
        SIM["Simuladores Offline (CrForgeAdapter / RoyaleSimAdapter)"]
    end

    subgraph MOD_A["Modulo A — Captura e Visao (aegiscr.capture + aegiscr.vision)"]
        CAP["FrameSource Thread-Safe (ScrcpyH264 / Win32PrintWindow)"]
        HUD["Fast HUD Path CPU ONNX (CardEmbedder, Elixir, Timer, TowerHP)"]
        ARENA["Arena Path DirectML ONNX (YOLO11s-CR + SideCls-32 + ArenaByteTracker)"]
        GATE["Uncertainty & Confidence Gate (Debounce N-de-M, UNKNOWN_UNIT)"]
    end

    subgraph MOD_SIM["Simulacao e Ruido (aegiscr.sim)"]
        VDEG["VisionDegradationSim (Matriz de Confusao + Ruido Correlacionado)"]
    end

    subgraph MOD_B["Modulo B — Estado da Partida (aegiscr.state)"]
        MS["MatchState Canonico v1 (N<=64 Entidades + Global + Tatico)"]
        BELIEF["BeliefTracker (Ciclo 8 Cartas + Elixir [min,mode,max] + Zero Stealth Leak)"]
        LEDGER["PendingActionLedger (Reserva de Elixir + Janela Deploy 1.0-1.5s)"]
        TACT["TacticalAnalyzer (Ameaca/Rota, ETA, Trade, Contra-Ataque)"]
    end

    subgraph MOD_G["Modulo G — Adaptacao (aegiscr.adaptation)"]
        PROF["OpponentProfiler (Cartas Reveladas, Arquetipo, Combos, Decaimento Exp.)"]
    end

    subgraph MOD_CDEF["Modulos C, D, E, F — Decisao Hibrida (aegiscr.decision)"]
        L1["Camada 1: StrategicModeContext (Pesos de Postura e Modo)"]
        L2["Camada 2: EntityAttentionPolicy ONNX (Transformer 2-5M + LegalPlacementMask)"]
        L3D["Camada 3E: DefenseModule (Triagem, Kite/Pull, Economia)"]
        L3O["Camada 3D: OffenseModule (Push, Sinergia, Ciclo Inimigo, Pressao Dupla)"]
        L3C["Camada 3F: CounterAttackModule (Decisao Pos-Defesa Independente)"]
        SHIELD["SafetyShield (Guardrail Anti-Letal / Anti-Ruido / Anti-Duplo-Gasto)"]
    end

    subgraph RUNTIME["Orquestracao e Execucao (aegiscr.runtime)"]
        EXEC["ActionExecutor Desacoplado (Confirmacao de Execucao)"]
    end

    subgraph MOD_H["Modulo H — Aprendizado Continuo Governado (aegiscr.learning)"]
        TEL["Telemetria Parquet + SQLite + Frames Hard-Mined"]
        MINE["Failure Miner & Scenario Generator"]
        REG["Model Registry Imutavel (champion / challenger / fallback)"]
    end

    LIVE --> CAP
    CAP --> HUD
    CAP --> ARENA
    HUD --> GATE
    ARENA --> GATE
    GATE --> MS

    SIM --> VDEG
    VDEG --> MS

    MS --> BELIEF
    MS --> LEDGER
    BELIEF --> TACT
    LEDGER --> TACT
    MS --> TACT
    BELIEF --> PROF
    TACT --> PROF

    MS --> L1
    TACT --> L1
    PROF --> L1

    MS --> L2
    BELIEF --> L2
    TACT --> L2
    PROF --> L2
    L1 --> L2

    L2 --> L3D
    L2 --> L3O
    L2 --> L3C
    L3D --> SHIELD
    L3O --> SHIELD
    L3C --> SHIELD

    SHIELD --> EXEC
    EXEC --> LEDGER
    EXEC --> LIVE
    EXEC --> SIM

    MS -.-> TEL
    SHIELD -.-> TEL
    EXEC -.-> TEL
    TEL --> MINE
    MINE -.->|"Treino Offline CUDA + Portoes"| REG
    REG -.->|"Promocao Atomica Read-Only"| L2
    REG -.->|"Promocao Atomica Read-Only"| ARENA
```

### 2.2 Fronteiras de Pacotes e Direção Acíclica de Dependências

O grafo de importação do `AegisCR` é estritamente acíclico (`DAG`), impedindo acoplamento circular como o observado em projetos legados onde `vision` importava constantes de `sim` ou `decks.py` usava caminhos absolutos para outros repositórios (`RoyaleBot/decks.py:6-10` `[VERIFICADO]`):

```mermaid
flowchart LR
    CORE["aegiscr.core (CardRegistry, Schemas, Geometry 18x32)"]
    CAP["aegiscr.capture"]
    VIS["aegiscr.vision"]
    SIM["aegiscr.sim"]
    STATE["aegiscr.state"]
    ADAPT["aegiscr.adaptation"]
    DEC["aegiscr.decision"]
    TRAIN["aegiscr.training"]
    LEARN["aegiscr.learning"]
    EVAL["aegiscr.eval"]
    RUN["aegiscr.runtime"]

    CORE --> CAP
    CORE --> VIS
    CORE --> SIM
    CORE --> STATE
    STATE --> ADAPT
    STATE --> DEC
    ADAPT --> DEC
    VIS --> STATE
    SIM --> STATE
    DEC --> RUN
    CAP --> RUN
    VIS --> RUN
    LEARN --> RUN
    SIM --> TRAIN
    DEC --> TRAIN
    EVAL --> TRAIN
    EVAL --> LEARN
```

---

## 3. Contratos Canônicos de Dados (Schemas Compartilhados)

Todos os contratos são imutáveis por tick (`@dataclass(frozen=True, slots=True)` ou `msgspec.Struct` tipado) e carregam versionamento de esquema (`schema_version`) e digest do catálogo de cartas (`catalog_sha256`).

### 3.1 Sistema de Coordenadas Canônico
- **Grade lógica:** `18 × 32` tiles (`x ∈ [0.0, 18.0]`, `y ∈ [0.0, 32.0]`), sempre na perspectiva do agente na metade inferior (`y ∈ [0.0, 16.0)` = lado aliado; `y = 16.0` = rio; `y ∈ (16.0, 32.0]` = lado inimigo). Pontes centradas em `x = 3.5` (esquerda) e `x = 14.5` (direita).
- **Normalização geométrica 3D:** Ao vivo, a conversão tela → arena usa mapeamento linear por partes (`BoardWarp`) ancorado nas 6 torres, rio e margens, compensando perspectiva e deslocando o ponto de ancoragem das tropas terrestres em direção aos pés (`foot_offset_k = 0.25`, validado em `ClashAI/pipeline/obs_contract.py` e `RoyaleBot/bridge.py:45` `[VERIFICADO]`) e usando a sombra projetada para tropas aéreas.
- **Discretização de ações:** Grade de posicionamento `18 × 32` (`576` tiles inteiros) com suporte opcional de sub-tile `36 × 64` no treinamento em `crforge`, sempre filtrado pela máscara geométrica exata de colocação legal (`LegalPlacementMask`: bolsões de rio, cantos traseiros, área das torres vivas, zona desbloqueada após queda de torre princesa inimiga, feitiços globais vs tropas/construções, e restrições especiais como Miner/Goblin Barrel/Royal Delivery).

### 3.2 Esquemas Principais

```text
CardRegistry (Imutável, carregado no boot com catalog_sha256):
  card_id: int (0 = PAD, 1 = UNKNOWN_CARD, 2..M = slugs canônicos)
  slug: str (ex.: "hog_rider", "musketeer", "fireball")
  elixir_cost: int (1..10, ou dinâmico para Mirror)
  category: enum {TROOP, BUILDING, SPELL_PROJECTILE, SPELL_AOE, CHAMPION_HERO}
  form_flags: bitmask {BASE, EVOLUTION, HERO}
  target_mask: bitmask {GROUND, AIR, BUILDINGS_ONLY}
  layer: enum {GROUND, AIR}
  speed_tiles_s: float
  range_tiles: float
  deploy_time_s: float
  spawn_count: int
  placement_class: enum {STANDARD_OWN_SIDE, ANYWHERE, RIVER_RESTRICTED, SPELL_GLOBAL}

EntityToken (até N = 64 entidades ordenadas por |y - 16.0| e urgência):
  track_id: int                  # ID persistente (ArenaByteTracker ou UID do simulador)
  card_id: int                   # 1 = UNKNOWN_UNIT se conf < tau_cls (NUNCA "Knight")
  form_id: int                   # 0=base, 1=evo, 2=hero, 3=unknown
  side_probs: float[3]           # [p_ally, p_enemy, p_unknown] (soma = 1.0)
  x, y: float                    # Coordenadas canônicas [0..18, 0..32]
  vx, vy: float                  # Velocidade estimada (tiles/s, filtro Kalman / motor)
  hp_frac: float                 # [0.0..1.0], 0.0 se hp_known == False
  hp_known: bool                 # True somente com leitura/simulação válida
  deploy_remaining_s: float      # Tempo restante de invocação (0.0 se ativo)
  deploy_known: bool
  layer: enum {GROUND, AIR, SPELL, UNKNOWN}
  status_flags: bitmask          # ONLY visually observable cues: SHIELD, FROZEN, SLOWED, RAGE, CHARGING, HIDDEN_TESLA_OPEN
  age_s: float                   # Tempo desde primeira observação
  det_conf: float                # Confiança visual [0..1] (1.0 em sim limpo)
  source_mask: enum {SIM_CLEAN, SIM_DEGRADED, LIVE_CV}

MatchState v1 (Emitido a cada frame/step):
  schema_version: "match_state_v1"
  catalog_sha256: str
  match_id: str
  frame_seq: int
  monotonic_ms: int
  match_time_s: float            # [0..300+]
  phase: enum {PRE_MATCH, SINGLE_1X, DOUBLE_2X, TRIPLE_3X, OVERTIME, TIEBREAKER, ENDED}
  elixir_rate_per_s: float       # 1/2.8, 1/1.4, 1/0.933
  own_elixir: float              # Leitura bruta / sim [0.0..10.0]
  own_elixir_effective: float    # own_elixir - PendingActionLedger.reserved_elixir
  own_elixir_conf: float         # [0..1]
  hand_slots: HandSlot[4]        # {card_id, form_id, cost, ready_mask, conf}
  next_card_id: int              # Próxima carta da fila (1 = UNKNOWN se ocluso)
  towers: TowerState[6]          # [OWN_L, OWN_R, OWN_K, OPP_L, OPP_R, OPP_K]
                                 # cada: {alive, hp_abs, hp_max_est, hp_frac, hp_known, conf, activated}
  entities: EntityToken[<=64]    # Entidades visíveis/rastreadas
  projectiles: ProjectileToken[<=16] # {card_id, side_probs, x, y, vx, vy, target_x, target_y, tti_s}
  vision_health: VisionHealth    # {frame_age_ms, hud_ok, arena_fps, mean_det_conf, ocr_glitches}
```

---

## 4. Especificação Técnica por Módulo

### 4.1 Módulo A — Captura e Percepção Visual (`aegiscr.capture`, `aegiscr.vision`) [Resumo]

*(Especificação completa de datasets, arquiteturas, ROIs, calibração e benchmarks detalhada em `VISION_SYSTEM_DESIGN.md`.)*

- **Captura Thread-Safe (`aegiscr.capture`):** Dois provedores plugáveis (`ScrcpyH264Source` via streaming H.264 sem disco e `Win32PrintWindowSource` para captura direta de janela sem roubo de foco). Buffer de leitura única mais recente (`maxsize=1`, evitando filas atrasadas), timestamp monotônico obrigatório e descarte determinístico de frames acima de `max_age_ms = 250 ms` (corrigindo a condição de corrida SD/HD sem lock verificada em `ClashRoyaleBuildABot/emulator.py:284-292` `[VERIFICADO]`). Inclui máquina de estados de tela (`MENU`, `LOADING`, `MATCH_BANNER_VS`, `IN_MATCH`, `POST_MATCH`) para impedir inferência de combate em telas de menu e durante o banner `"VS"` nos primeiros `3,5 s`.
- **Pipeline Visual de Duas Velocidades (`aegiscr.vision`):**
  1. ***Fast HUD Path* (CPU ONNX, `<= 10 ms`):** `CardEmbedder` métrico de 128-D com similaridade de cosseno + máscara de carta pronta/acinzentada (agnóstico a deck, inspirado na arquitetura de `4,93 ms` do `CRBAB` `[VERIFICADO]`); `ElixirReader` (CNN compacta + filtro de histerese coerente com a taxa de regeneração da fase); `TimerPhaseReader` (CNN de dígitos + fallback monotônico protegido contra saltos inválidos `< -2 s` ou `> +15 s`, inspirado na guarda de `RoyaleBot/play_via_crbab.py:157-166` `[VERIFICADO]`); `TowerHPReader` com **calibração dinâmica do nível da torre nos primeiros `0..3 s` da partida** (inferindo o HP máximo real para níveis 1–15 e eliminando a constante hardcoded `3052/4824` verificada no `CRBAB` `[VERIFICADO]`) e debounce monotônico decrescente.
  2. ***Arena Perception Path* (DirectML ONNX na RX 580, `<= 35 ms`):** Detector único `YOLO11s-CR` (`640×640`) com identificação nativa de time ou classificador acoplado `SideCls-32` (`1,15 MB`, verificado no `RoyaleBot` `[VERIFICADO]`), alimentando o rastreador `ArenaByteTracker` (filtro de Kalman em espaço `18 × 32` + associação Hungarian + memória de barra de HP oclusa por até `3,0 s` inspirada no `CRBYTETracker` do `KataCR` `[VERIFICADO]`). **Zero PaddleOCR full-arena por frame** (gargalo de ~80–150 ms verificado em `KataCR/state_builder.py:206` `[VERIFICADO]`).
  3. ***Uncertainty & Confidence Gate*:** Debouncing temporal N-de-M frames (`2-de-3` para novas ameaças, `1-de-1` apenas para feitiços rápidos de alta confiança como Goblin Barrel/Rocket/Fireball) e preservação explícita de `UNKNOWN_UNIT` com `det_conf < τ` para que `DefenseModule` e `SafetyShield` reajam sob incerteza controlada em vez de alucinar tropas erradas.

---

### 4.2 Módulo B — Compreensão do Estado da Partida (`aegiscr.state`)

O Módulo B transforma observações instantâneas (visuais ou simuladas) em uma representação coerente, fisicamente consistente e taticamente acionável.

#### 4.2.1 `BeliefTracker` (Fog-of-War Estrito: Ciclo + Elixir Probabilístico)
O `BeliefTracker` mantém a hipótese de estado oculto do adversário utilizando **unicamente eventos públicos**, garantindo simetria total entre `CrForgeAdapter`, `RoyaleSimAdapter` e tempo real.

- **Rastreamento de Ciclo de 8 Cartas (FIFO com `UNKNOWN`):**
  - Inicialização no início da partida: `8` slots no estado `UNKNOWN_SLOT_0..7` (nenhuma suposição de mão inicial, alinhado à realidade de rede onde o servidor oculta a mão inicial do oponente — fato de semântica de jogo confirmado em `cr-memory-reader` e `ClashAI/pipeline/opponent_hand.py` `[VERIFICADO]`).
  - Ao detectar uma carta inimiga confirmada `c` (após deduplicação de spawn):
    - Se `c` já está nos slots conhecidos, move-a para a **cauda da fila de 8 posições** (`plays_to_return = 4`, pois em Clash Royale uma carta jogada requer 4 outras jogadas para retornar à mão).
    - Se `c` é nova e restam slots `UNKNOWN`, substitui o primeiro slot `UNKNOWN` candidato na janela de mão e move `c` para a cauda.
    - Suporte explícito a **Mirror** (quando a carta `c` jogada está marcada como recém-jogada fora de ciclo, infere `Mirror` como carta distinta na fila, padrão verificado em `ClashAI/pipeline/opponent_hand_v2.py` `[VERIFICADO]`) e **Campeões em campo** (ciclo efetivo temporariamente reduzido para **3 cartas** enquanto o campeão inimigo permanecer vivo na arena, retornando a 4 cartas na morte).
  - Saída por carta conhecida: `in_hand_prob ∈ [0, 1]`, `plays_to_return ∈ {0, 1, 2, 3, 4}`, `last_played_s`.
- **Deduplicação de Spawns Multi-Unidades e Filhos Invocados (`SpawnDeduplicator`):**
  - Baseado na mecânica verificada em `ClashAI/pipeline/opp_elixir_count.py:41-219` `[VERIFICADO]`: enxames nativos (Skeleton Army, Minion Horde, Barbarians, Recruits, Graveyard) geram múltiplos `EntityToken` na mesma janela espaço-temporal (`Δt <= 1,5 s` ou até `10 s` para Graveyard, raio `<= 3,5` tiles) e são colapsados em **um único evento de gasto de carta**.
  - Filhos gerados por tropas/construções já em campo (esqueletos da Witch/Tombstone, goblins do Goblin Hut, golemites do Golem, morcegos da Night Witch, esqueletos do Skeleton Barrel após estouro) são identificados por proximidade ao emissor vivo ou posição de morte recente (`Δt <= 1,0 s`, `r <= 2,5` tiles) e **não descontam elixir nem alteram a fila de ciclo**.
- **Estimador Probabilístico de Elixir Adversário (`[e_min, e_mode, e_max]`):**
  - Opera em unidades finas inteiras (inspirado na aritmética exata `ElixirLaw` do `RoyaleGym` `[VERIFICADO]`, sem deriva de ponto flutuante): inicia em `e_mode = 5.0` no início do combate (ajustável ao instante real do primeiro tick de geração, `5.0` ou `6.0` dependendo do alinhamento do banner `"VS"` `[VERIFICADO]` em `RoyaleGym`/`ClashAI`), mantendo um intervalo de confiança `[e_min, e_max]` que **alarga** proporcionalmente a:
    - incerteza do relógio de início (`±0.5` elixir);
    - cada `UNKNOWN_UNIT` inimiga não atribuída a carta conhecida (`Δe_min -= cost_max_plausible`, `Δe_max -= cost_min_plausible`);
    - vazamento potencial por cap de 10 de elixir (quando `e_mode` atinge `10.0`, o excesso é descartado e a incerteza contrai pela fronteira superior `<= 10.0`).
  - **Rebase rígido por consistência física:** se o oponente jogar uma carta confirmada de custo `C` enquanto `e_mode < C`, ocorre rebase imediato `e_mode = max(e_mode, C) - C`, com atualização do intervalo `[e_min, e_max]` e registro de evento de calibração na telemetria (para auditar se houve subestimação de tempo ou spawn perdido).
- **Garantia Zero Stealth Leak:** O `BeliefTracker` e o `MatchState` rejeitam qualquer atributo de entidades em estado `STATUS_INVISIBLE` ou `STATUS_HIDDEN` inimigo (Royal Ghost invisível, Archer Queen sob manto, Tesla submersa não revelada). Se uma tropa conhecida entra em invisibilidade após ser vista, ela permanece apenas como **hipótese decrescente no `BeliefTracker`** (última posição conhecida + raio de expansão por velocidade máxima + `conf` decaindo exponencialmente), nunca como coordenada exata obtida do motor.

#### 4.2.2 `PendingActionLedger` (Consistência de Ações e Latência de Deploy)
Elimina simultaneamente dois defeitos críticos verificados nas referências: (i) registro de jogada antes da confirmação do toque (`RoyaleBot/live.py:255-271` `[VERIFICADO]`) e (ii) ações fantasma contadas como executadas sem efeito (`KataCR/eval.py:257-266` `[VERIFICADO]`):

- **Ciclo de Vida de uma Ação (`ActionTicket`):**
  1. `PROPOSED`: gerado pelo `SafetyShield` com `(slot_idx, card_id, cost, tile_x, tile_y, issued_ms)`.
  2. `DISPATCHED`: somente após confirmação do `ActionExecutor` (retorno síncrono do toque/comando sem erro). Reserva imediatamente `reserved_elixir += cost` e bloqueia re-disparo no mesmo slot por `deploy_window_s = card.deploy_time_s + 0.45 s` (~`1,2–1,5 s`).
  3. `CONFIRMED`: liquidado assim que a visão/simulador confirma (a) queda compatível no elixir próprio **ou** (b) rotação do slot da mão **ou** (c) surgimento da tropa/feitiço aliado em raio `<= 2,5` tiles de `(tile_x, tile_y)`.
  4. `EXPIRED_UNCONFIRMED`: se após `1,8 s` nenhum sinal de confirmação ocorrer, libera `reserved_elixir`, incrementa contador de rejeição/desync na telemetria e aciona alerta de saúde (`vision_health` / `executor_health`).
- **Efeito direto:** `own_elixir_effective = max(0.0, own_elixir - sum(reserved_elixir))` impede completamente o *double-spend* durante o ~1 s de latência de deploy.

#### 4.2.3 `TacticalAnalyzer` (Extração de Variáveis Táticas Estruturadas)
Calcula a cada ciclo um objeto `TacticalSnapshot` determinístico (`O(N)` para `N <= 64`) consumido tanto pela rede neural (como vetor de features auxiliares) quanto pelos especialistas táticos:

| Métrica Tática (`TacticalSnapshot`) | Definição Técnica | Uso Principal |
|---|---|---|
| `lane_threat_left / right` | "Custo de ignorar" (*cost of ignoring*, inspirado em `ClashAI/threat_value.py` `[VERIFICADO]`): dano esperado projetado à torre princesa/rei nos próximos `6,0 s` somado sobre tropas inimigas na rota, ponderado por `hp_frac`, `dps`, `target_mask` e `det_conf` | `DefenseModule`, `StrategicModeContext` |
| `min_eta_left / right` | Menor tempo estimado até o primeiro impacto na torre (usando posição extrapolada `+Δt_pipeline` e velocidade Kalman `vx, vy` ou velocidade nominal do catálogo) | Janela crítica de defesa / `SafetyShield` |
| `elixir_delta_est` | `(own_elixir_effective + ally_board_elixir_equiv) - (opp_elixir_mode + opp_board_elixir_equiv)` com banda de incerteza `±(opp_elixir_max - opp_elixir_min)/2` | `OffenseModule`, `CounterAttackModule`, `StrategicModeContext` |
| `surviving_push_left / right` | Valor ponderado (HP absoluto estimado × DPS × proximidade da ponte `y ∈ [8, 17]`) de tropas aliadas sobreviventes após neutralização de ameaça na rota | Gatilho do `CounterAttackModule` |
| `spell_cluster_targets` | Top-3 centróides espaciais de agrupamento inimigo dentro do raio dos feitiços atualmente na mão, com `expected_elixir_value` + `tower_chip_dmg` | `DefenseModule` / `OffenseModule` |
| `king_activation_window` | Sinal booleano + geometria alvo se existe tropa inimiga elegível para ativação de Torre do Rei (ex.: Hog Rider, Goblin Barrel, Miner, Bandit, Mega Knight) com carta de pull/Tornado na mão e Rei inativo | `DefenseModule` |
| `tower_race_state` | Diferencial de coroas, menor torre viva própria e inimiga (HP absoluto estimado), tempo restante até Tiebreaker e letalidade direta por feitiços na mão (`lethal_spell_window`) | `StrategicModeContext`, `OffenseModule` |

---

### 4.3 Módulo C — Inteligência Estratégica Híbrida em 3 Camadas (`aegiscr.decision`)

#### 4.3.1 Justificativa da Arquitetura Híbrida em 3 Camadas
As auditorias demonstraram empiricamente os limites das duas abordagens extremas:
- **Regras puras / heurísticas (`ClashRoyaleBuildABot`, `Hasty-CR` v1):** determinísticas e fáceis de depurar, mas incapazes de coordenar posicionamento fino entre 120+ cartas ou adaptar-se a interações emergentes `[VERIFICADO]`.
- **Rede neural monolítica sem guardrails (`RoyaleBot/live.py`, `KataCR` GPT):** colapsam frente a pequeno deslocamento de domínio visual, despejam elixir precocemente (`52% <= 3` elixir no `RoyaleBot` `[VERIFICADO]`), desperdiçam feitiços em alvos mortos ou falham em defesas óbvias sob ruído de visão.
- **Evidência positiva híbrida (`ClashAI`):** a combinação de um Transformer entidade+patch agnóstico a deck (`GenModel`), memória episódica causal (`MatchMemory`), postura macro (`PostureHead`) e pós-processadores/rollouts seletivos (`decision_options.py`, `search_s0.py`) produziu o nível mais alto de sofisticação estratégica auditado `[VERIFICADO]`.

O `AegisCR` formaliza essa lição em **3 camadas com responsabilidades ortogonais e auditáveis**:

```mermaid
flowchart LR
    IN["MatchState + BeliefTracker + TacticalSnapshot + OpponentProfile"]
    L1["Camada 1: StrategicModeContext (Distribuicao sobre 7 Modos + Prioridades)"]
    L2["Camada 2: EntityAttentionPolicy (Transformer 2-5M ONNX CPU) -> Top-K Propostas + Logits + Aux"]
    L3["Camada 3: Especialistas Taticos (Defense / Offense / CounterAttack) -> Ajuste & Rerank"]
    SS["SafetyShield (Invariantes Fisicas, Anti-Letal, Anti-Ruido, Cooldown)"]
    OUT["ActionProposal Final (WAIT ou slot + tile_x + tile_y + auditoria)"]

    IN --> L1
    IN --> L2
    L1 --> L2
    L2 --> L3
    L1 --> L3
    L3 --> SS
    SS --> OUT
```

#### 4.3.2 Camada 1 — `StrategicModeContext`
Avalia continuamente o macroestado da partida (recalculado a cada decisão e suavizado por histerese temporal de `2,0 s` para evitar oscilação nervosa entre modos) produzindo um vetor de pesos normalizado `mode_weights ∈ Δ^7` sobre os 7 modos estratégicos:
1. `DEFEND` (prioridade de sobrevivência quando `lane_threat` excede limiar ou `min_eta < 4,5 s`);
2. `COUNTER_ATTACK` (transição ativa quando o `CounterAttackModule` detecta sobreviventes aliados elegíveis pós-defesa);
3. `ATTACK_SINGLE_LANE` (construção de push coordenado na rota dominante ou na rota cuja defesa inimiga está fora de ciclo);
4. `DUAL_LANE_PRESSURE` (pressão simultânea nas duas rotas contra decks pesados/beatdown ou quando há vantagem de elixir em 2x/3x);
5. `ELIXIR_BANK_CYCLE` (acúmulo de elixir até `8,5–9,5` sem vazar, ou rotação barata atrás da Torre do Rei para realinhar mão);
6. `SPELL_CYCLE_TIEBREAKER` (modo de fechamento defensivo + ciclo de feitiços quando `phase ∈ {OVERTIME, TIEBREAKER}` e a diferença de HP de torre é fechável por feitiços com risco baixo);
7. `RETREAT_TOWER_TRADE` (abandono calculado de torre condenada para converter elixir em contra-ataque letal na outra rota ou garantir troca de torres favorável).

O vetor `mode_weights` entra como condicionamento na Camada 2 (concatenado ao token global da rede neural) e controla quais especialistas da Camada 3 recebem prioridade de pontuação.

#### 4.3.3 Camada 2 — `EntityAttentionPolicy` (Política Neural Core)
- **Arquitetura:** Transformer Pre-Norm compacto (~`2,5M–4,5M` parâmetros, latência alvo `<= 10 ms` em CPU ONNX no Ryzen 5 5500X3D `[HIPÓTESE]`, ancorada nos `6,9 ms` do `RoyaleBot` e no design `d=128..192`, 4 camadas, 4–6 cabeças do `ClashAI/model_gen.py` `[VERIFICADO]`):
  - **Codificador de Entidades (`<= 64` tokens):** embedding de `card_id` + `form_id` + projeção linear de features contínuas (`x, y, vx, vy, hp_frac, hp_known, side_probs, deploy_remaining_s, det_conf, status_flags`) + codificação posicional de Fourier 2D (8 frequências `sin/cos` sobre `(x/18, y/32)`). Entidades marcadas `UNKNOWN_UNIT` recebem embedding dedicado e peso de atenção modulado por `det_conf`.
  - **Codificador de Contexto Global + Oponente (1 token global + até 8 tokens de `OpponentProfile`):** fase da partida, relógio, elixir efetivo próprio, distribuição `[e_min, e_mode, e_max]` inimiga, HP/estado das 6 torres, `mode_weights`, resumo do `TacticalSnapshot` e tokens de cartas reveladas do oponente (com `in_hand_prob` e `plays_to_return`).
  - **Codificador Equivariante da Mão (4 tokens de mão + 1 token `next`):** invariante à ordem dos slots (como no `GenModel` do `ClashAI` `[VERIFICADO]`), tornando a política **100% agnóstica a deck** — sem acoplamento rígido a 8 cartas específicas.
  - **Cabeça de Ação Fatorada com Máscara Estrita (`LegalPlacementMask`):**
    1. `act_vs_wait`: probabilidade de agir neste passo vs aguardar (`p_act = σ(z_act)`), treinada com calibração de ritmo de elixir.
    2. `slot_head`: ponteiro dot-product sobre os 4 slots da mão, mascarado por `ready_mask ∧ (cost <= own_elixir_effective)`.
    3. `spatial_head`: condicionada no embedding `(card_id, form_id)` do slot escolhido, produzindo logits fatorados sobre a grade `18 × 32` (`576` tiles) mascarados por `LegalPlacementMask` (impossibilitando fisicamente jogadas ilegais em água, território bloqueado ou sobre torres vivas).
  - **Cabeças Auxiliares (Treino + Diagnóstico + Rerank):**
    - `aux_value`: distribuição de diferencial final de coroas (`7` classes: `-3..+3`) + escalar de valor `V(s)`.
    - `aux_opp_elixir`: estimativa supervisionada de elixir adversário (força a representação interna a rastrear economia mesmo sob oclusão).
    - `aux_dmg_delta_5s`: previsão de saldo de dano em torres nos próximos `5 s` (usada no treinamento e para validar se o estado é crítico).
    - `aux_counter_value`: valor esperado de converter a posição atual em contra-ataque vs acumular elixir.

#### 4.3.4 Camada 3 — Especialistas Táticos, Reranking Opcional e `SafetyShield`
A política neural produz as **Top-K propostas candidatas** (`K = 4..8`, incluindo sempre `WAIT`) com suas probabilidades `π_θ(a|s)`. A Camada 3 atua de forma transparente e auditável:
- **Modo Online (Tempo Real, orçamento `<= 2 ms`):** Os módulos `DefenseModule`, `OffenseModule` e `CounterAttackModule` calculam bônus/penalidades interpretáveis `Δscore(a_k)` e, quando necessário, injetam até `2` candidatos geométricos canônicos (ex.: posição exata de pull 4-3 de construção defensiva ou finalização letal por feitiço) no conjunto Top-K para pontuação conjunta com o crítico `V(s)` e `π_θ(a|s)`.
- **Modo Offline / Alta Computação (`crforge` Rollout Reranker opcional):** Em avaliação, geração de dados de treino ou análise em hardware dedicado, os Top-K candidatos podem ser reclassificados por rollouts curtos (`4–8 s`) usando o mecanismo `fork_from` zero-copy do `crforge` (`~103–216 µs/fork` `[VERIFICADO]` em `audit_sims.md`), sempre condicionando o adversário simulado apenas ao `BeliefTracker` público (evitando o viés *"DISCLOSED OPTIMISM"* documentado em `ClashAI/pipeline/search_s0.py:96-98` `[VERIFICADO]`).
- **`SafetyShield` (Última Fronteira Inviolável):**
  1. **Bloqueio de Ações Ilegais / Duplo-Gasto:** Rejeita qualquer ação cujo `cost > own_elixir_effective`, cujo slot esteja bloqueado no `PendingActionLedger`, ou cujo tile viole `LegalPlacementMask`.
  2. **Escudo Anti-Ruído Visual:** Exige persistência temporal (`N-de-M` frames) antes de comprometer cartas caras (`cost >= 4`) em reação a uma única detecção de baixa confiança (`det_conf < 0,65`), evitando desperdiçar feitiços em falsos positivos de menu/VFX.
  3. **Trava de Finalização Letal (`Lethal Guard`):** Se existe feitiço na mão capaz de destruir uma torre princesa/rei inimiga instantaneamente (com margem de segurança de HP considerando erro de OCR/nível) e nenhuma torre própria cairá antes do impacto do feitiço, eleva o feitiço letal à prioridade máxima.
  4. **Trava Anti-Vazamento e Anti-Spam de Elixir:** Evita ficar ocioso em `10,0` de elixir (`anti_leak`) e bloqueia jogadas ofensivas sem defesa quando `min_eta < 3,5 s` e `lane_threat > limiar_crítico`, preservando sempre reserva mínima para não repetir o colapso de disciplina de elixir do `RoyaleBot` (`52%` das jogadas em `<= 3` elixir `[VERIFICADO]`).
  5. **Auditoria Completa:** Todo override ou ajuste do `SafetyShield` grava `raw_policy_top1`, `final_action` e `override_reason_code` na telemetria do Módulo H.

#### 4.3.5 Semântica Explícita das 9 Decisões Estratégicas Obrigatórias

| # | Decisão Estratégica | Gatilho de Estado (`MatchState` + `Belief` + `Tactical`) | Camadas Envolvidas | Comportamento Esperado & Restrição |
|---|---|---|---|---|
| 1 | **Atacar (`Attack`)** | Ameaça defensiva controlada (`lane_threat < τ_def`), `own_elixir_effective >= limiar_push`, janela favorável de ciclo/elixir | `StrategicMode` (`ATTACK_SINGLE_LANE`) + `EntityAttentionPolicy` + `OffenseModule` | Posiciona tanque/win-condition na rota ótima com suporte escalonado; nunca compromete elixir que deixe rota vulnerável sem resposta |
| 2 | **Defender (`Defend`)** | `lane_threat >= τ_def` ou `min_eta <= 5,0 s` ou feitiço/tropa inimiga em território aliado | `StrategicMode` (`DEFEND`) + `EntityAttentionPolicy` + `DefenseModule` + `SafetyShield` | Seleciona menor custo suficiente (troca positiva), prioriza pull/kite para centro e ativação de Rei, usa predição cinemática `+1,2 s` |
| 3 | **Contra-atacar (`Counter-Attack`)** | Ameaça neutralizada + `surviving_push >= τ_surv` + cartas de suporte/win-con na mão + `opp_elixir_mode` baixo | `CounterAttackModule` (avaliação independente) + `StrategicMode` (`COUNTER_ATTACK`) + `EntityAttentionPolicy` | Adiciona tanque/feitiço/win-con sincronizado com sobreviventes na ponte; caso desfavorável, cancela e acumula elixir |
| 4 | **Guardar Elixir (`Bank Elixir`)** | Arena vazia ou ameaça tolerável (`chip < IGNORE_FRAC`), `own_elixir_effective < 9,0`, mão desalinhada ou vantagem de fase (`1x` aguardando `2x`) | `StrategicMode` (`ELIXIR_BANK_CYCLE`) + `EntityAttentionPolicy` (`WAIT`) + `SafetyShield` | Emite `WAIT` disciplinado até `8,5–9,5` elixir; impede despejo prematuro (`<= 3` elixir) e previne vazamento em `10,0` |
| 5 | **Pressionar uma Rota (`Press a Lane`)** | Inimigo investiu pesado atrás do Rei (`cost >= 5`) na rota oposta OU counter-chave inimigo acabou de sair do ciclo (`plays_to_return >= 3`) | `OffenseModule` + `OpponentProfiler` + `EntityAttentionPolicy` | Aplica punição rápida na rota oposta ou na rota sem counter, forçando gasto defensivo inimigo e quebrando o push inimigo |
| 6 | **Dividir Tropas (`Split Troops`)** | Carta divisível na mão (ex.: Archers, Royal Recruits, Skeletons, Wall Breakers, Zappies, Three Musketeers) + ausência de ameaça concentrada ou adversário com feitiço pesado de alto valor | `EntityAttentionPolicy` + `OffenseModule` (`anti_spell_value`) | Posiciona na linha central (`x ∈ {8, 9}`, atrás da Torre do Rei ou ponte central) negando valor de feitiço (Fireball/Poison/Rocket) e gerando pressão dupla |
| 7 | **Responder a Ameaças (`Respond to Threats`)** | Emergência tática imediata: Goblin Barrel/Miner em rota de torre, Sparky/Inferno carregando, Balloon/Hog cruzando ponte, stack denso de tropas | `DefenseModule` + `SafetyShield` (alta prioridade) | Resposta imediata compensada por `deploy_time_s` + `tti_s`, com janela de pré-posicionamento para projéteis e reset para unidades de carga |
| 8 | **Explorar Vantagem (`Exploit Advantage`)** | `elixir_delta_est >= +3,0` (com banda de confiança positiva) OU 1 coroa à frente nos últimos `45 s` OU torre inimiga no alcance de ciclo de feitiços | `StrategicMode` (`DUAL_LANE_PRESSURE` ou `SPELL_CYCLE_TIEBREAKER`) + `OffenseModule` | Converte vantagem em estrangulamento de recurso (pressão dupla) ou transição segura para defesa hermética + ciclo de feitiços sem arriscar virada |
| 9 | **Recuar / Trocar Torre (`Retreat / Tower-Trade`)** | Torre princesa própria com HP irrecuperável frente a push letal (`custo_defesa > valor_torre` e `overdefend` perderia o jogo) | `StrategicMode` (`RETREAT_TOWER_TRADE`) + `DefenseModule` + `OffenseModule` | Suspende gasto fútil na torre condenada, preserva elixir para contra-push de 3 coroas/troca na rota oposta e reposiciona defesa para proteger a Torre do Rei |

---

### 4.4 Módulo D — Estratégia Ofensiva (`OffenseModule` em `aegiscr.decision.offense`)

O `OffenseModule` estrutura o ataque como um problema de **timing, sinergia, economia e geometria**, evitando ataques cegos ou repetitivos:

1. **Detecção de Janela Ofensiva (`OffenseWindowEvaluator`):**
   - Só libera prioridade ofensiva quando a solvência defensiva é satisfeita (`own_elixir_effective - push_cost >= min_emergency_reserve`, onde `min_emergency_reserve` varia conforme fase `1x/2x/3x` e risco do arquétipo do oponente).
   - Detecta 4 janelas canônicas: *(a)* **Janela de Ciclo** (principal carta defensiva inimiga registrada no `OpponentProfiler` está com `plays_to_return ∈ {3, 4}`); *(b)* **Janela de Punição** (inimigo gastou `>= 5` de elixir na retaguarda da rota oposta); *(c)* **Janela de Vantagem de Elixir** (`elixir_delta_est >= +2,5`); *(d)* **Janela de Tempo/Tiebreaker** (necessidade de dano em torre para virar ou consolidar).
2. **Construção de Push e Sinergia de Cartas:**
   - Usa metadados do `CardRegistry` (velocidade, HP, papel `TANK / WINCON / SUPPORT_AIR / SUPPORT_SPLASH / SPELL_SUPPORT`) para calcular a **ordem e o espaçamento de deploy**:
     - Tropas lentas (`speed <= 1,2` tiles/s) iniciam atrás da Torre do Rei (`y ∈ [1, 3]`) para regenerar elixir antes de cruzar a ponte (`y = 16`).
     - Tropas rápidas (`Hog Rider`, `Wall Breakers`, `Battle Ram`) entram na ponte sincronizadas quando o tanque absorve o primeiro foco ou quando o oponente está sem construção/counter em mão.
   - **Penalidade Anti-Valor de Feitiço (*Anti-Spell-Value*):** Se o `OpponentProfiler` revelou feitiço médio/pesado (`Fireball`, `Poison`, `Lightning`, `Rocket`, `Arrows`), o `OffenseModule` aplica penalidade espacial a posicionamentos que agrupem múltiplas tropas vulneráveis junto à própria torre princesa (conceito inspirado em `ClashAI/doctrine.py` `[VERIFICADO]`).
3. **Análise de Custo-Benefício:**
   - Avalia cada candidato ofensivo `a_k` via `E[tower_damage] / elixir_cost - E[counterpush_risk]`, combinando o valor da política neural com a previsão de dano `aux_dmg_delta_5s`. Bloqueia ataques em rota "morta" (torre inimiga já destruída quando a outra rota está crítica e não há caminho realista para o Rei).
4. **Pressão de Rota Dupla (`Dual-Lane Pressure`):**
   - Ativada automaticamente contra arquétipos pesados (Beatdown / LavaLoon / Golem) ou quando há vantagem estrutural de elixir em `2x/3x`: divide o foco defensivo do oponente aplicando pressão na rota oposta (`split` ou punição leve `2–4` elixir) para impedir a formação de um combo monolítico indefensável.

---

### 4.5 Módulo E — Estratégia Defensiva (`DefenseModule` em `aegiscr.decision.defense`)

O `DefenseModule` implementa defesa quantitativa, geométrica e resiliente a ruído visual — superando tanto a defesa binária simplista (`y <= 12` de `RoyaleBot/policy.py:107-118` `[VERIFICADO]`) quanto regras presas a um único deck (`play_via_crbab.py` `[VERIFICADO]`):

1. **Triagem e Priorização de Ameaças (`ThreatTriager`):**
   - Classifica toda unidade/grupo inimigo por **custo de ignorar** (*cost of ignoring* em fração de HP de torre, inspirado em `ClashAI/threat_value.py` `[VERIFICADO]`):
     - *Nível 0 — Ignorável (`< 5%` torre):* tropa isolada quase morta que a própria torre elimina sem ajuda → resposta ótima é `WAIT` (preservar elixir).
     - *Nível 1 — Chip moderado (`5%–15%` torre):* responder somente com troca neutra/positiva ou se a unidade iniciar contra-ataque.
     - *Nível 2 — Ameaça séria (`15%–40%` torre ou win-condition ativa):* defesa obrigatória priorizando economia de elixir.
     - *Nível 3 — Emergência letal (`> 40%` torre, torre crítica ou unidade de longo alcance travando na torre):* defesa imediata com foco em interceptação/reset.
   - Separação estrita de camadas (`AIR` vs `GROUND` vs `BUILDINGS_ONLY`): nunca atribui tropa estritamente terrestre para responder a ameaça puramente aérea (ex.: Balloon/Lava Hound), exceto como *kite* terrestre intencional para tropas que atacam unidades.
2. **Predição de Movimento Inimigo (`KinematicPredictor`):**
   - Projeta a posição de cada unidade inimiga `Δt = t_pipeline + card.deploy_time_s` (~`1,0–1,4 s`) à frente usando velocidade estimada pelo `ArenaByteTracker` (Kalman) limitada pela velocidade nominal da carta no `CardRegistry`, seguindo o caminho até o alvo mais próximo (torre ou construção).
   - Essencial para posicionamento preciso de feitiços em movimento (`Log`, `Arrows`, `Fireball`, `Snowball`) e interceptação de tropas rápidas (`Hog Rider`, `Ram Rider`, `Goblin Barrel`).
3. **Geometria de Kite, Pull e Ativação de Torre do Rei:**
   - **Pull central de construções (posições canônicas 4-3 / 3-3):** calcula coordenadas defensivas que puxam `BUILDINGS_ONLY` para o alcance simultâneo das duas Torres Princesas, maximizando o DPS gratuito das torres.
   - **Kite de rota oposta:** para tropas lentas corpo-a-corpo (`PEKKA`, `Mega Knight`, `Prince`, `Valkyrie`, `Giant Skeleton`), pontua positivamente distrações leves posicionadas próximo à linha central (`x ∈ {8, 9}`) arrastando a ameaça para a rota oposta sob fogo cruzado das torres.
   - **Ativação da Torre do Rei:** se o Rei aliado está inativo (`activated == False`) e o oponente joga alvo elegível (`Hog`, `Goblin Barrel`, `Bandit`, `Mega Knight`, `Miner`) com carta de pull/Tornado ou distração dupla na mão, eleva a prioridade da geometria de ativação, pois o ganho estrutural de DPS permanente supera pequeno dano inicial na Princesa.
4. **Economia de Elixir e Proteção Anti-Overdefend:**
   - Calcula o **orçamento defensivo máximo** proporcional ao custo da ameaça + criticidade da torre.
   - Inibe *over-defend* quando defensores aliados vivos já possuem DPS suficiente para abater a ameaça antes de dano crítico (`projected_remaining_threat < IGNORE_FRAC`), salvo se o adversário tiver feitiço letal conhecido contra o defensor atual.
5. **Interação com o `SafetyShield` sob Ruído de CV:**
   - Se a única ameaça detectada é um `UNKNOWN_UNIT` com baixa confiança (`det_conf < 0,65`), aguarda `1–2` frames adicionais de confirmação (exceto se `min_eta < 2,0 s`), evitando reações espúrias a artefatos de compressão H.264 ou explosões VFX.

---

### 4.6 Módulo F — Estratégia de Contra-Ataque (`CounterAttackModule` em `aegiscr.decision.counterattack`)

Conforme especificado nos requisitos arquiteturais, o contra-ataque **não é um subproduto acidental** do ataque nem da defesa: ele possui um avaliador explícito e independente acionado na **janela pós-defesa** (quando uma ameaça inimiga foi neutralizada ou está prestes a morrer com `projected_remaining_threat <= 0`).

#### 4.6.1 Variáveis de Entrada da Avaliação Pós-Defesa
1. **Tropas Aliadas Sobreviventes:** conjunto de entidades aliadas vivas na rota defendida (ou convergindo para a ponte `y ∈ [8, 17]`), agregando:
   - `hp_effective_abs` (HP restante estimado; se `hp_known == False`, usa estimativa conservadora penalizada pela incerteza);
   - `role_mix` (tanque/mini-tanque vivo capaz de absorver dano da torre, ou suporte frágil de alto DPS como Musketeer/Wizard/Archers que exige tanque à frente);
   - `bridge_eta_s` (tempo até os sobreviventes cruzarem a ponte — define a janela exata para sincronizar reforço).
2. **Recursos Próprios:** `own_elixir_effective` e presença na mão de:
   - carta de sinergia complementar (tanque/win-condition na frente de suporte sobrevivente, ou suporte/feitiço rápido atrás de tanque sobrevivente);
   - reserva mínima de segurança pós-investimento (`own_elixir_effective - addon_cost >= emergency_floor`).
3. **Recursos e Ciclo Estimados do Adversário (`BeliefTracker` + `OpponentProfiler`):**
   - `opp_elixir_mode` e banda `[e_min, e_max]` (se o oponente acabou de gastar pesado e está em déficit `opp_elixir_max <= 4,0`, a janela de conversão é máxima);
   - disponibilidade estimada de counters de área/feitiço do adversário (`in_hand_prob` para Fireball, Poison, Mega Knight, Valkyrie, construções).

#### 4.6.2 Regra de Decisão Explícita (`CONVERT` vs `BANK_AND_CHIP`)

```mermaid
flowchart TD
    POST["Evento Pos-Defesa (Ameaca Neutralizada + Sobreviventes Aliados na Rota)"]
    CHECK1{"Sobreviventes com valor >= limiar_min e bridge_eta_s <= 4.5s?"}
    CHECK2{"Elixir proprio >= custo_reforco + reserva_emergencia E carta sinergica na mao?"}
    CHECK3{"Risco de counter imediato inimigo aceitavel (opp_elixir baixo OU counter fora de ciclo)?"}
    SCORE["Calcular CounterValueScore = E[dano_torre] + E[forca_gasto_inimigo] - Risco_SpellValue - Risco_ContraPunição"]
    DEC{"CounterValueScore > limiar_conversao?"}
    ACT_CONV["CONVERTER EM CONTRA-ATAQUE (Ativa modo COUNTER_ATTACK + injeta/prioriza reforco sincronizado na ponte)"]
    ACT_BANK["GUARDAR ELIXIR E ACEITAR CHIP (Mantem sobreviventes como pressao gratuita + retorna a ELIXIR_BANK_CYCLE)"]

    POST --> CHECK1
    CHECK1 -- "Nao" --> ACT_BANK
    CHECK1 -- "Sim" --> CHECK2
    CHECK2 -- "Nao" --> ACT_BANK
    CHECK2 -- "Sim" --> CHECK3
    CHECK3 -- "Nao" --> ACT_BANK
    CHECK3 -- "Sim" --> SCORE
    SCORE --> DEC
    DEC -- "Sim" --> ACT_CONV
    DEC -- "Nao" --> ACT_BANK
```

- **Proteção contra Erro Clássico de Bots:** Se um suporte sobrevivente tem HP crítico (`< 25%`, eliminável pela torre em 1–2 disparos) ou o oponente dispõe de feitiço de alto valor em mão (`opp_elixir_mode >= 5` e `in_hand_prob(splash/spell) > 0,7`), o `CounterAttackModule` **rejeita explicitamente a conversão**, deixa o sobrevivente forçar uma reação barata ou dar dano de *chip* gratuito e preserva o elixir próprio.

---

### 4.7 Módulo G — Adaptação ao Adversário (`aegiscr.adaptation` — `OpponentProfiler`)

O `OpponentProfiler` modela o adversário de forma incremental e **não-estacionária** durante a partida (apenas com dados públicos do `BeliefTracker` e eventos de combate):

1. **Reconhecimento Incremental de Cartas e Arquétipo:**
   - Mantém o conjunto de cartas reveladas `R_opp` (`0..8` cartas, incluindo formas `Evolution`/`Hero` observadas) e infere continuamente a distribuição de probabilidade sobre famílias de arquétipo (`CYCLE`, `BEATDOWN`, `CONTROL`, `SIEGE`, `BAIT`, `BRIDGE_SPAM`, `GRAVEYARD_CHIP`, `UNKNOWN`) comparando `R_opp` com priors estatísticos extraídos de decks reais (similar ao censo `loadable_decks.json` / `meta_decks.json` verificado em `ClashAI` e `RoyaleBot` `[VERIFICADO]`).
   - Identifica `win_conditions` reveladas e **respostas defensivas críticas** observadas contra as próprias cartas (ex.: *"adversário respondeu ao meu Hog Rider com Cannon na posição central"* → associa `Cannon` como `primary_counter(HogRider)`).
2. **Detecção de Combinações Recorrentes e Hábitos Táticos:**
   - Registra pares/triplas de cartas jogadas dentro de janela causal (`Δt <= 4,0 s`, mesma rota ou rota coordenada) como `recurring_combos` (ex.: `Ice Golem + Hog`, `Lava Hound + Balloon`, `Goblin Barrel + Princess`).
   - Estima vetores comportamentais contínuos:
     - `aggression_index` (frequência de ataques na ponte / elixir médio ao atacar);
     - `lane_preference` (`left` vs `right` vs `dual_lane`);
     - `defense_style` (preferência por construções, feitiços ou contra-ataque pesado);
     - `overcommit_tendency` (propensão a gastar até `<= 2` elixir em ataque, sinalizando vulnerabilidade a punição na rota oposta).
3. **Decaimento Exponencial (Modelagem Explícita de Adversário Não-Estacionário):**
   - Jogadores humanos mudam radicalmente de comportamento entre `1x`, `2x` e `Overtime` (ex.: ocultam uma carta surpresa como Freeze/Graveyard/Rocket até o minuto 2:00, invertem a rota de ataque após perder uma torre ou trocam de defesa previsível após serem punidos).
   - Todas as estatísticas comportamentais do `OpponentProfiler` utilizam **média móvel exponencial com meia-vida adaptativa** (`λ_half = 45 s` em `1x`, reduzida para `25 s` em `2x/OT` e reset parcial de `50%` após queda de torre ou revelação de carta nova de impacto):
     $$w(\Delta t) = 2^{-\Delta t / \lambda_{\text{half}}}$$
   - Dessa forma, uma adaptação ou troca de padrão do oponente recalibra rapidamente o perfil sem ficar presa ao comportamento do primeiro minuto.
4. **Injeção na Decisão:**
   - O `OpponentProfile` exporta: *(i)* um vetor denso normalizado para a `EntityAttentionPolicy` (permitindo adaptação neural implícita) e *(ii)* consultas simbólicas rápidas (`counter_in_hand_prob(my_card)`, `spell_value_risk()`, `expected_lane_pressure()`) para `OffenseModule`, `DefenseModule` e `CounterAttackModule`.

---

### 4.8 Módulo H — Aprendizado Contínuo Governado (`aegiscr.learning`) [Resumo]

*(Especificação completa de armazenamento, mineração de falhas, active learning, registry imutável, comparação estatística, rollback e portões de governança detalhada em `CONTINUOUS_LEARNING_PLAN.md`.)*

- **Separação Absoluta entre Coleta Online e Mutação Offline:** Em execução ao vivo, o runtime **nunca modifica pesos de rede neural**. Os arquivos `.onnx` ativos são montados em modo somente leitura a partir do slot `champion` do `ModelRegistry` (contraste direto com a falha verificada em `Hasty-CR/RLBrain.finish_match()`, que sobrescrevia `gs_live.pt` in-place após 1 única partida real sob visão ruidosa `[VERIFICADO]`).
- **Loop Fechado Auditável:** Telemetria estruturada em **Parquet** + índice relacional em **SQLite** + amostragem seletiva de frames difíceis (com cota de disco compatível com os ~160 GB livres do host `[VERIFICADO]`) → `FailureMiner` gera cenários determinísticos de regressão e fila de rotulagem ativa para CV → retreinamento offline em GPU CUDA na nuvem → validação em 4 níveis + portões estatísticos (IC de Wilson 95% / bootstrap pareado) → promoção atômica `challenger -> champion` ou `rollback` instantâneo para `fallback`.

---

## 5. Matriz de Justificativa Arquitetural Ancorada nas 8 Referências

| Decisão Arquitetural no `AegisCR` | Referência(s) Ancoradas | Evidência de Auditoria | Impacto no Projeto |
|---|---|---|---|
| **Simulador primário `CrForgeAdapter` + secundário `RoyaleSimAdapter`** (rejeitando `Hasty-CR/sim`) | `crforge`, `RoyaleGym`, `Hasty-CR`, `RoyaleBot` | `crforge`: `100,0%` tick-exact (`20.763/20.763` partidas) `[VERIFICADO]`; `RoyaleSim`: `~40,5%` divergência de desfecho em 200 ghosts `[DOCUMENTADO]` e vazamento `STATUS_INVISIBLE` em `obs.py:2836-2850` `[VERIFICADO]`; `Hasty-CR/sim`: bug de 4 coroas (`sim/match.py:799-802`) `[VERIFICADO]` | Elimina bugs de física/regras na fonte e mitiga sim-to-real gap estrutural |
| **Contrato unificado `MatchState` v1 + `VisionDegradationSim` calibrado** | `ClashAI`, `RoyaleBot` | `ClashAI/obs_contract.py:547-615` (`degrade()` calibrado) `[VERIFICADO]` vs `RoyaleBot` (`obs_noise.py` i.i.d. sem atraso + `56%` ghost → `2/76` ao vivo) `[VERIFICADO]` | Alinha distribuição treino ↔ inferência sob ruído visual e atraso real |
| **Inferência 100% ONNX Runtime (DirectML + CPU), treino em CUDA nuvem** | `RoyaleBot`, `ClashRoyaleBuildABot`, `KataCR` | Host real = RX 580 8 GB sem CUDA (`32,83 ms` YOLO11s DirectML `[VERIFICADO]`); `CRBAB` ONNX CPU `~29,7 ms` `[VERIFICADO]`; `KataCR` 3 frameworks + `WHEA Event ID 18` com dual YOLOv8l `[VERIFICADO]`/`[DOCUMENTADO]` | Garante estabilidade térmica/driver e ciclo `<= 60 ms` no hardware real |
| **Proibição de fallback para `"Knight"` + `CardRegistry` único validado por SHA** | `RoyaleBot`, `ClashRoyaleBuildABot` | `RoyaleBot/decks.py:246-256` mapeia unknown/padding → `"Knight"`; `play_via_crbab.py:241-258` tem 5 nomes incompatíveis com catálogo `[VERIFICADO]`; `CRBAB` mapeia barra órfã para `Units.KNIGHT` `[VERIFICADO]` | Elimina bugs silenciosos de identidade que corrompem defesa e contagem de elixir |
| **`TowerHPReader` calibrado dinamicamente em `t=0..3s` + sem PaddleOCR full-arena** | `ClashRoyaleBuildABot`, `KataCR`, `ClashAI` | `CRBAB` hardcoda `3052/4824` no `TowerHPReader._accept_hp` `[VERIFICADO]`; `KataCR` executa PaddleOCR na arena inteira em `state_builder.py:206` `[VERIFICADO]`; `ClashAI/levels.py` escala por nível `[VERIFICADO]` | Funciona em qualquer nível de torre (1–15) sem estourar orçamento de latência |
| **`BeliefTracker` público + `SpawnDeduplicator` + `PendingActionLedger`** | `ClashAI`, `RoyaleGym`, `RoyaleBot`, `KataCR`, `cr-memory-reader` | `ClashAI/opp_elixir_count.py` + `opponent_hand_v2.py` `[VERIFICADO]`; `RoyaleGym` `ElixirLaw` `[VERIFICADO]`; `RoyaleBot/live.py:255-271` registrava antes do toque e `KataCR/eval.py:257-266` tinha ações fantasma `[VERIFICADO]`; semântica de deploy ~1s `[VERIFICADO]` | Rastreamento fiel de ciclo/elixir sem violar fog-of-war e sem double-spend |
| **Política Transformer agnóstica a deck (`EntityAttentionPolicy`) + Especialistas + `SafetyShield`** | `ClashAI`, `Hasty-CR`, `RoyaleBot` | `ClashAI/model_gen.py` (ponteiros equivariantes + cabeça espacial fatorada) `[VERIFICADO]`; `Hasty-CR` `TokenPolicy` `[VERIFICADO]`; falha de disciplina de elixir no `RoyaleBot` (`52% <= 3` elixir) `[VERIFICADO]` | Generaliza entre decks/metas mantendo segurança tática e economia de elixir |
| **`CounterAttackModule` explícito e independente + `OpponentProfiler` com decaimento exponencial** | `RoyaleBot`, `ClashAI` | `RoyaleBot/play_via_crbab.py:471-487` demonstrou necessidade de regra explícita de contra-ataque (mas limitada a Hog 2.6) `[VERIFICADO]`; `ClashAI/match_memory.py` captura eventos de partida `[VERIFICADO]` | Formaliza contra-ataque e adaptação não-estacionária para qualquer deck |
| **Aprendizado contínuo 100% offline com portões estatísticos e registry imutável** | `Hasty-CR`, `RoyaleBot`, `ClashAI` | `Hasty-CR` sobrescrevia `gs_live.pt` após 1 partida real `[VERIFICADO]`; `RoyaleBot` (`ghosts.py`, `rhythm.py`, `generations.py`) e `ClashAI` (`rl_gate.py`, `e1_eval.py`) provaram eficácia de portões pareados `[VERIFICADO]` | Impede regressão catastrófica em produção e permite rollback atômico |
| **Conformidade estrita (zero memória/Frida/hooking)** | `cr-memory-reader` | `cr-memory-reader` lê `/proc/<pid>/mem` e injeta hook (estritamente não conforme; aproveitado apenas para compreensão de semântica do motor 20 Hz / 18×32 / fila de deploy) `[VERIFICADO]` | Mantém o `AegisCR` integralmente limpo, portável e aderente à fronteira ética/técnica |

---

## 6. Limites Conhecidos da Arquitetura (Transparência Técnica)

1. **Dependência de Assets para o Simulador Primário:** O uso pleno do `CrForgeAdapter` requer o fornecimento legal dos assets de cliente (`-Pcrforge.assetSource`) e JDK 21 `[VERIFICADO]`. Na ausência temporária desses assets durante a Fase 1–2, o sistema inicializa via `RoyaleSimAdapter` (com correção obrigatória do bug de stealth) e migra para `CrForgeAdapter` antes de qualquer promoção de modelo competitivo.
2. **Incerteza Irredutível de Informação Oculta:** Mesmo com `BeliefTracker` e `OpponentProfiler` ótimos, as 4 cartas iniciais do adversário e cartas ainda não jogadas permanecem estruturalmente ocultas até a primeira revelação — não existe (nem é desejável por vias não conformes) reconstrução de 100% de certeza.
3. **Resolução Fina sob Oclusão Severa de VFX:** Em batalhas de `3x` elixir com sobreposição densa de enxames e feitiços, a confiança de detecção cairá inevitavelmente; a arquitetura absorve essa degradação via `ArenaByteTracker`, `UNKNOWN_UNIT` e `VisionDegradationSim` em vez de assumir visão perfeita.
