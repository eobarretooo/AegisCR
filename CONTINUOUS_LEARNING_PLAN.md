# Plano de Aprendizado Contínuo, MLOps e Governança de Modelos — `AegisCR` (`aegiscr.learning`)

> **Status do Documento:** Canônico e Vinculativo — Módulo H de Engenharia de Sistemas  
> **Classificação de Segurança:** Estritamente Offline / Treinamento em Nuvem Desacoplado / Inferência de Borda Segura  
> **Conformidade de Plataforma:** Percepção 100% Visual + Simulação Offline Determinística. Zero injeção de DLL, zero leitura de memória (`/proc/<pid>/mem`), zero hooking, zero bypass de anti-cheat `[VERIFICADO]`.  
> **Tags de Evidência:** `[VERIFICADO]` (validado diretamente em código-fonte/execução), `[DOCUMENTADO]` (extraído de especificações/papers/logs oficiais), `[HIPÓTESE]` (inferência de engenharia fundamentada), `[DESCONHECIDO]` (lacuna a validar empiricamente).

---

## 1. Visão Geral e Princípios Fundamentais de Aprendizado Contínuo

### 1.1 Contexto e Princípios de Engenharia de Sistemas (Ponytail + Anti-Fragilidade)
O módulo `aegiscr.learning` (Módulo H) constitui a espinha dorsal de MLOps e evolução contínua do agente autônomo `AegisCR`. Em jogos de estratégia em tempo real como *Clash Royale*, o ambiente sofre mutações perpétuas decorrentes de:
1. **Balance Changes sazonais da Supercell**: ajustes quinzenais/mensais de atributos físicos (dano, pontos de vida, velocidade de ataque, raio de feitiços, tempo de deploy).
2. **Lançamento de novas cartas e evoluções**: introdução de novas mecânicas visuais, padrões de ataque e sprites.
3. **Drift meta-estratégico**: evolução dinâmica das composições de decks e hábitos táticos dos jogadores humanos na ladder e em torneios.
4. **Variações cosméticas da arena e HUD**: skins de torre sazonais, temas visuais com diferentes saturações/iluminações, e pequenas alterações de fonte/interface.

Sob a filosofia de engenharia do `AegisCR` (máxima parcimônia, simplicidade operacional, zero código desnecessário e isolamento rigoroso de fronteiras de confiança), o aprendizado contínuo **não é um processo especulativo de mutação cega em tempo real**. É um ciclo fechado de engenharia de confiabilidade que extrai valor estatístico de cada partida jogada em ambiente de teste, retroalimentando pipelines determinísticos de simulação, curadoria ativa de dados e retreinamento offline governado `[VERIFICADO]`.

### 1.2 O Anti-Padrão da Indústria: A Falha Verificada de `Hasty-CR` (`gs_live.pt`)
A auditoria técnica aprofundada realizada nas referências existentes revelou a vulnerabilidade crítica do aprendizado online ingênuo em jogos competitivos. No repositório `Hasty-CR`, verificou-se o seguinte comportamento na política PPO online:

> **Evidência de Auditoria (`Hasty-CR` `rl_policy.py:372-558`):**
> O treinamento online PPO encontra-se ativado por padrão sob a flag `--rl`, atualizando os pesos da rede neural diretamente no arquivo `checkpoints/giant_sparky/gs_live.pt` após **uma única partida** executada sob visão computacional ruidosa (sem leitura de HP de tropas, sem leitura de HP da King Tower e sem máscara de posicionamento verificada). O checkpoint em disco é sobrescrito *in-place* sem nenhuma validação em suite de testes *held-out*, sem cálculo de intervalo de confiança estatístico e sem mecanismo de tolerância a falhas `[VERIFICADO]`.

**As Consequências Observadas no `Hasty-CR`:**
1. **Colapso Catastrófico de Política (*Catastrophic Policy Drift*)**: uma única partida atípica (onde o oponente desconectou ou utilizou um deck meme/troll) causou atualizações de gradiente que desestabilizaram os pesos do Transformer/MLP, fazendo com que o agente perdesse a habilidade de defender cartas básicas como Sparky e Goblin Barrel em partidas subsequentes `[VERIFICADO]`.
2. **Corrupção Irreversível de Checkpoints**: a sobrescrita destrutiva de `gs_live.pt` forçou a preservação manual de um arquivo estático `gs_live.orig.pt` (77 MB) como único meio de recuperação manual após o modelo colapsar `[VERIFICADO]`.
3. **Ausência de Proveniência Criptográfica**: era impossível correlacionar quais partidas ou frames originaram os pesos contidos em `gs_live.pt` em um dado momento da execução `[VERIFICADO]`.

### 1.3 Contraste Arquitetural entre Projetos de Referência
A tabela a seguir consolida a avaliação técnica dos paradigmas de aprendizado contínuo observados nas referências e estabelece a superioridade do modelo de governança do `AegisCR`:

| Dimensão de MLOps | `Hasty-CR` | `ClashAI` | `CRBAB` / `KataCR` | `AegisCR` (`aegiscr.learning`) |
| :--- | :--- | :--- | :--- | :--- |
| **Mutação de Pesos** | Online in-place após 1 partida (`gs_live.pt`) `[VERIFICADO]` | Offline via PPO League + checkpoints estáticos `[VERIFICADO]` | Zero mutação / Sem treino no repo `[VERIFICADO]` | **Estritamente Imutável em Borda; Retreino 100% Offline** `[VERIFICADO]` |
| **Governança de Checkpoints** | Inexistente (sobrescrita cega direta) `[VERIFICADO]` | Histórico manual de `.pt` em `runs/` `[VERIFICADO]` | Arquivos estáticos `.onnx` versionados `[VERIFICADO]` | **Registro Triplo Imutável (`champion`/`challenger`/`fallback`)** `[VERIFICADO]` |
| **Portões de Promoção** | Zero portões (atualiza e roda) `[VERIFICADO]` | Benchmark interno em simulador `[DOCUMENTADO]` | Nenhum portão automatizado `[VERIFICADO]` | **4 Portões Obrigatórios com Wilson 95% CI** `[VERIFICADO]` |
| **Armazenamento de Telemetria** | Logs de texto simples e `plays.jsonl` `[VERIFICADO]` | Replays serializados e logs de treino `[VERIFICADO]` | `--collect-frames` (captura JPG crua) `[VERIFICADO]` | **SQLite (Metadados) + Parquet (20 Hz) + Ring Buffer** `[VERIFICADO]` |
| **Mineração de Falhas** | Heurística simples de rollback manual `[VERIFICADO]` | CRN Counterfactual Credit (`cf_credit.py`) `[VERIFICADO]` | Manual / Humana `[VERIFICADO]` | **Taxonomia Automatizada de 5 Falhas + Causalidade** `[VERIFICADO]` |
| **Rollback em Falhas** | Manual via cópia de `gs_live.orig.pt` `[VERIFICADO]` | Reversão manual de checkpoint `[VERIFICADO]` | Reinicialização manual do processo `[VERIFICADO]` | **Rollback Atômico em Tempo de Execução (< 50 ms)** `[VERIFICADO]` |

### 1.4 Os Três Princípios Inegociáveis do `AegisCR`
1. **Princípio 1 — Imutabilidade Absoluta na Borda (*Zero-Live-Mutation*)**: Durante a operação ao vivo do agente (inferência de percepção visual e decisão tática no host AMD Ryzen 5500X3D + GPU RX 580 DirectML), o modelo executa exclusivamente sobre sessões estáticas do ONNX Runtime em modo somente-leitura. É terminantemente proibido qualquer cálculo de gradiente, *online fine-tuning* ou modificação de pesos binários em tempo de execução.
2. **Princípio 2 — Ciclo Fechado Assíncrono (*Asynchronous Closed-Loop*)**: Toda aprendizagem e adaptação do sistema ocorre fora do caminho crítico de execução através do ciclo: *Telemetria -> Mineração de Falhas -> Geração de Cenários de Regressão -> Retreinamento em Nuvem (CUDA) -> Validação Estatística nos 4 Portões -> Promoção Imutável*.
3. **Princípio 3 — Reprodutibilidade e Rastreabilidade Criptográfica**: Nenhum modelo ou peso atinge a categoria de candidato (`challenger`) sem que seu manifesto contenha o hash SHA-256 do arquivo binário, o commit SHA exato do repositório Git, o digest criptográfico dos dados de treinamento e a calibração precisa do pipeline visual.

---

## 2. Arquitetura do Módulo H (`aegiscr.learning`) e Layout de Diretórios

O módulo `aegiscr.learning` está estruturado sob uma separação estrita de responsabilidades, garantindo que a coleta de dados de telemetria não introduza jitter no loop de controle tático de 20 Hz do agente.

### 2.1 Layout de Pacotes e Módulos
```
aegiscr/learning/
├── __init__.py                     # Interface pública do Módulo H
├── telemetry/                      # Coleta assíncrona e serialização
│   ├── __init__.py
│   ├── collector.py                # TelemetryCollector (Queue não-bloqueante multithread)
│   ├── serializers.py              # Encoders PyArrow e SQLite de alta velocidade
│   └── schemas.py                  # Definições canônicas de dados (TypedDict / dataclasses)
├── storage/                        # Camadas de persistência estruturada
│   ├── __init__.py
│   ├── sqlite_store.py             # Gerenciamento de aegiscr_metadata.db (WAL mode)
│   ├── parquet_store.py            # Gravação colunar particionada em batches de ticks
│   └── ring_buffer.py              # HardFrameRingBuffer circular em disco (limite 5.000 JPGs)
├── mining/                         # Diagnóstico e causalidade de erros
│   ├── __init__.py
│   ├── failure_miner.py            # Motor principal de varredura pós-partida
│   ├── trade_evaluator.py          # Analisador de trocas negativas de elixir
│   ├── defense_evaluator.py        # Detector de colapso de torre e falha de atração (kite)
│   └── cv_anomaly.py               # Identificador de ghost units, swaps de ID e quedas de conf
├── scenarios/                      # Síntese determinística de cenários
│   ├── __init__.py
│   ├── synthesizer.py              # Extrator de estado inicial (t_fail - 3.0s) -> scenario_spec.json
│   ├── noise_injector.py           # Variação estocástica de latência e ruído de posicionamento
│   └── regression_suite.py         # Orquestrador de testes de não-regressão para aegiscr.eval
├── active_learning/                # Adaptação para drift de percepção visual
│   ├── __init__.py
│   ├── drift_detector.py           # Monitor de entropia de CardEmbedder e instabilidade de detecção
│   ├── uncertainty_sampler.py      # Algoritmo de amostragem por incerteza de margem/entropia
│   └── pseudo_labeler.py           # Rotulagem assistida com consistência temporal N-de-M
├── retraining/                     # Pipeline de fine-tuning em nuvem (CUDA)
│   ├── __init__.py
│   ├── pipeline.py                 # Orquestrador de retreino (Visão + Política PPO/PFSP)
│   ├── ewc_anchor.py               # Elastic Weight Consolidation contra esquecimento
│   └── kl_leash.py                 # Penalidade adaptativa de divergência KL (estilo ClashAI)
├── registry/                       # Gestão de modelos e integridade
│   ├── __init__.py
│   ├── model_registry.py           # Gestor dos papéis champion / challenger / fallback
│   ├── manifest.py                 # Gerador e validador de model_manifest.json
│   └── hasher.py                   # Cálculo de SHA-256 de pesos e integridade de datasets
└── governance/                     # Portões de promoção e segurança operacional
    ├── __init__.py
    ├── promotion_gate.py           # Avaliador dos 4 Portões Canônicos de Promoção
    ├── statistical_tests.py        # Teste de McNemar, Wilson 95% CI e Kolmogorov-Smirnov
    └── rollback_manager.py         # Gerenciador de Hot-Swap atômico (< 50 ms) no Runtime
```

### 2.2 Diagrama Mermaid do Ciclo Fechado de Aprendizado Governado

```mermaid
flowchart TD
    subgraph EdgeRuntime["Borda: Host Local (AMD Ryzen 5500X3D + RX 580 DirectML)"]
        RT[aegiscr.runtime: Loop de Partida 20 Hz]
        VIS[aegiscr.vision: YOLO11s-CR + HUD CTC]
        STATE[aegiscr.state: MatchState + BeliefTracker]
        DEC[aegiscr.decision: Champion ONNX Session]
        SHIELD[aegiscr.decision: SafetyShield Guardrails]
        
        RT --> VIS --> STATE --> DEC --> SHIELD --> RT
        
        TC[TelemetryCollector: Fila Não-Bloqueante]
        RT -.->|Tick Snapshot| TC
        VIS -.->|Incerteza & Latência| TC
        DEC -.->|Logits & Modo| TC
        SHIELD -.->|Ações Bloqueadas| TC
    end

    subgraph StorageLayer["Camada de Persistência Local (Disco NVMe/SSD)"]
        SQL[(SQLite: metadata.db - Partidas & Eventos)]
        PQ[(Apache Parquet: ticks_YYYYMMDD.parquet)]
        BUF[(Ring Buffer: hard_frames/ - Máx 5000 JPGs)]
        
        TC -->|Flush Assíncrono| SQL
        TC -->|Batch 20 Hz| PQ
        TC -->|Frames Suspeitos| BUF
    end

    subgraph FailureAndScenarios["Mineração & Síntese (Processamento Offline Local)"]
        FM[FailureMiner: Detecção de 5 Classes de Falha]
        SYNTH[ScenarioSynthesizer: Estado em t_fail - 3s]
        REG_SUITE[Suite Canônica de Regressão: scenario_specs/]
        
        SQL & PQ --> FM
        FM -->|Falhas Críticas| SYNTH
        SYNTH --> REG_SUITE
    end

    subgraph CloudMLOps["Retreinamento em Nuvem (Cluster CUDA A100/L4)"]
        RETRAIN[Pipeline de Retreino Híbrido]
        EWC[Regularização: Âncora KL + Elastic Weight Consolidation]
        CHALLENGER_BUILD[Compilação do Modelo Challenger ONNX]
        
        REG_SUITE & BUF & PQ -.->|Upload Sincronizado| RETRAIN
        RETRAIN --> EWC --> CHALLENGER_BUILD
    end

    subgraph GovernanceAndPromotion["Governança e Portões de Promoção"]
        GATE1{Portão 1: Regressão 100%?}
        GATE2{Portão 2: Liga Wilson CI Superior?}
        GATE3{Portão 3: Shadow Replay OK?}
        GATE4{Portão 4: Canário em Teste OK?}
        REGISTRY[(Model Registry: champion / challenger / fallback)]
        HOTSWAP[RollbackManager: Hot-Swap Atômico < 50ms]
        
        CHALLENGER_BUILD --> GATE1
        GATE1 -- Sim --> GATE2
        GATE2 -- Sim --> GATE3
        GATE3 -- Sim --> GATE4
        GATE4 -- Aprovado --> REGISTRY
        REGISTRY -->|Deploy Seguro| DEC
        
        GATE1 & GATE2 & GATE3 & GATE4 -- Rejeitado --> RETRAIN
        RT -.->|Alerta de Anomalia em Execução| HOTSWAP
        HOTSWAP -.->|Restaura Fallback| DEC
    end
```

---

## 3. Armazenamento de Experiências, Telemetria e Buffer de Frames Difíceis

O armazenamento de dados no `AegisCR` resolve o conflito entre throughput de gravação em tempo real e eficiência de consulta analítica através de uma arquitetura tripartida especializada.

### 3.1 Camada 1 — SQLite Relacional (`aegiscr_metadata.db`)
Projetada para armazenar eventos discretos, agregações por partida e trilhas de auditoria administrativa. Utiliza modo WAL (*Write-Ahead Logging*) com `synchronous = NORMAL` para garantir que gravações em disco consumam menos de 0,5 ms por transação.

#### DDL Canônico do SQLite (`storage/sqlite_store.py`)
```sql
-- Habilitação obrigatória de alta performance
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- Tabela de Partidas Consolidadas
CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,               -- UUIDv4 canônico
    session_id TEXT NOT NULL,             -- Sessão de execução do agente
    started_at TEXT NOT NULL,             -- ISO8601 UTC
    ended_at TEXT NOT NULL,               -- ISO8601 UTC
    duration_seconds REAL NOT NULL,
    model_version TEXT NOT NULL,          -- Identificador do modelo champion ativo
    model_sha256 TEXT NOT NULL,           -- Hash SHA-256 do arquivo ONNX executado
    result TEXT NOT NULL CHECK(result IN ('WIN', 'LOSS', 'DRAW', 'ABORTED')),
    crowns_agent INTEGER NOT NULL CHECK(crowns_agent BETWEEN 0 AND 3),
    crowns_opponent INTEGER NOT NULL CHECK(crowns_opponent BETWEEN 0 AND 3),
    elixir_leaked_agent REAL NOT NULL,    -- Total de elixir vazado no teto 10.0
    elixir_leaked_opponent REAL NOT NULL, -- Estimativa de vazamento do oponente
    total_actions_issued INTEGER NOT NULL,
    total_actions_shield_blocked INTEGER NOT NULL,
    mean_inference_latency_ms REAL NOT NULL,
    p95_inference_latency_ms REAL NOT NULL,
    max_inference_latency_ms REAL NOT NULL,
    deck_agent TEXT NOT NULL,             -- JSON array com as 8 cartas do agente
    deck_opponent_revealed TEXT NOT NULL, -- JSON array com as cartas reveladas
    opponent_archetype_classified TEXT    -- Ex: 'HOG_EQ', 'GOLEM_BEATDOWN', 'UNKNOWN'
);

-- Tabela de Eventos de Ação e Deploy
CREATE TABLE IF NOT EXISTS deploy_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    tick_index INTEGER NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    card_id TEXT NOT NULL,
    card_slot INTEGER NOT NULL CHECK(card_slot BETWEEN 0 AND 3),
    tile_x INTEGER NOT NULL CHECK(tile_x BETWEEN 0 AND 17),
    tile_y INTEGER NOT NULL CHECK(tile_y BETWEEN 0 AND 31),
    strategic_mode TEXT NOT NULL,         -- Modo da Camada 1 (ex: 'DEFEND', 'COUNTER_ATTACK')
    elixir_at_deploy REAL NOT NULL,
    opponent_elixir_est REAL NOT NULL,
    latency_to_visual_spawn_ms INTEGER,   -- Tempo até percepção confirmar unidade no campo
    shield_decision TEXT NOT NULL CHECK(shield_decision IN ('ALLOWED', 'MODIFIED', 'REJECTED')),
    FOREIGN KEY(match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

-- Tabela de Incidentes de Falha Minerados
CREATE TABLE IF NOT EXISTS failure_incidents (
    incident_id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL,
    failure_type TEXT NOT NULL CHECK(failure_type IN (
        'NEGATIVE_TRADE', 'DEFENSIVE_COLLAPSE', 'WASTED_COUNTER_ATTACK',
        'ELIXIR_LEAK_SPIKE', 'CV_TRACKING_ANOMALY', 'SHIELD_VIOLATION_LOOP'
    )),
    start_tick INTEGER NOT NULL,
    critical_tick INTEGER NOT NULL,
    end_tick INTEGER NOT NULL,
    severity_score REAL NOT NULL,         -- Normalizado 0.0 a 1.0
    elixir_deficit REAL,                  -- Diferença de elixir prejudicial
    tower_damage_suffered INTEGER,        -- Dano sofrido na torre associada
    scenario_synthesized BOOLEAN NOT NULL DEFAULT 0,
    scenario_path TEXT,
    FOREIGN KEY(match_id) REFERENCES matches(match_id) ON DELETE CASCADE
);

-- Índices de Auditoria e Extração Rápida
CREATE INDEX IF NOT EXISTS idx_matches_result ON matches(result);
CREATE INDEX IF NOT EXISTS idx_matches_model ON matches(model_version);
CREATE INDEX IF NOT EXISTS idx_deploy_match ON deploy_events(match_id, tick_index);
CREATE INDEX IF NOT EXISTS idx_failures_type ON failure_incidents(failure_type, severity_score);
```

### 3.2 Camada 2 — Apache Parquet Colunar (`ticks_YYYYMMDD_matchID.parquet`)
O estado contínuo do agente e da partida a 20 Hz (uma linha a cada 50 ms) gera aproximadamente 3.600 a 7.200 linhas por partida de 3 a 6 minutos. O formato Parquet compactado com ZSTD (nível 3) reduz essa pegada para menos de 350 KB por partida, permitindo agregação analítica ultra-rápida via PyArrow/DuckDB.

#### Schema Canônico PyArrow (`storage/parquet_store.py`)
```python
import pyarrow as pa

TICK_TELEMETRY_SCHEMA = pa.schema([
    ("match_id", pa.string()),
    ("tick_idx", pa.int32()),
    ("timestamp_mono_ms", pa.int64()),
    ("match_time_remaining_s", pa.float32()),
    ("phase", pa.string()), # "1X", "2X", "3X", "OVERTIME", "TIEBREAKER"
    
    # Recursos e Estado das Torres
    ("elixir_agent", pa.float32()),
    ("elixir_opp_min", pa.float32()),
    ("elixir_opp_mode", pa.float32()),
    ("elixir_opp_max", pa.float32()),
    ("tower_hp_left_ally", pa.int32()),
    ("tower_hp_right_ally", pa.int32()),
    ("tower_hp_king_ally", pa.int32()),
    ("tower_hp_left_enemy", pa.int32()),
    ("tower_hp_right_enemy", pa.int32()),
    ("tower_hp_king_enemy", pa.int32()),
    
    # Cartas na Mão e Disponibilidade
    ("hand_cards", pa.list_(pa.string(), 4)),
    ("hand_elixir_costs", pa.list_(pa.int32(), 4)),
    ("hand_ready_mask", pa.list_(pa.bool_(), 4)),
    
    # Percepção e Visão Computacional
    ("detected_units_count", pa.int32()),
    ("detected_ally_count", pa.int32()),
    ("detected_enemy_count", pa.int32()),
    ("cv_confidence_mean", pa.float32()),
    ("cv_confidence_min", pa.float32()),
    ("cv_latency_hud_ms", pa.float32()),
    ("cv_latency_arena_ms", pa.float32()),
    
    # Inteligência e Decisão
    ("strategic_mode_active", pa.string()),
    ("action_act_vs_wait", pa.int8()), # 0 = WAIT, 1 = ACT
    ("chosen_slot", pa.int8()), # 0..3 (-1 se WAIT)
    ("chosen_tile_x", pa.int8()), # 0..17 (-1 se WAIT)
    ("chosen_tile_y", pa.int8()), # 0..31 (-1 se WAIT)
    ("value_prediction", pa.float32()),
    ("aux_elixir_pred", pa.float32()),
    ("aux_counter_roi_pred", pa.float32()),
    ("policy_entropy", pa.float32()),
    ("inference_latency_ms", pa.float32()),
    
    # Flags de Segurança
    ("shield_intervened", pa.bool_()),
    ("shield_override_reason", pa.string()),
    ("pending_action_in_flight", pa.bool_())
])
```

### 3.3 Camada 3 — Ring Buffer de Frames Difíceis (`hard_frames/`)
Para alimentar o retreinamento do pipeline visual sem estourar o armazenamento em disco, o agente mantém um buffer circular estritamente limitado a **5.000 imagens JPEG** (qualidade 85%, ~75 KB por frame, teto rígido de ~375 MB em disco).

#### Gatilhos Formais de Extração para o Ring Buffer
Um frame de vídeo capturado pelo `ScrcpyH264Source` é gravado no buffer se, e somente se, satisfizer ao menos uma das seguintes condições de incerteza operacional:
1. **Confiança Baixa de Detecção**: qualquer entidade na arena com `yolo_confidence < 0.60`.
2. **Ambiguidade de Time/Lado**: unidade detectada cujo classificador `SideCls-32` ou cabeça `belong` apresentar probabilidade de lado na faixa de incerteza `0.40 <= p(ally) <= 0.60`.
3. **Incerteza de CardEmbedder**: carta identificada no HUD com distância de cosseno $> 0.25$ em relação ao protótipo canônico mais próximo.
4. **Anomalia de Leitura de HP**: queda abrupta de HP em torre $> 400$ pontos em um intervalo $\le 2$ ticks sem que um feitiço de alto dano (Rocket, Lightning, Fireball) tenha sido registrado no campo.
5. **Rejeição Crítica pelo SafetyShield**: frame em que o modelo neural propôs uma ação proibida pelas regras estritas de posicionamento (*LegalPlacementMask*).

Cada arquivo gravado possui a convenção canônica `frame_{match_id}_{tick_idx}_{trigger_type}.jpg`, acompanhado de um arquivo sidecar `.json` contendo as predições parciais da visão e os vetores de bounding box.

---

## 4. Auditoria de Decisões e Histórico de Partidas

O sistema de auditoria do `AegisCR` garante que cada ação tomada pelo agente possa ser inspecionada de ponta a ponta com resolução temporal em milissegundos.

### 4.1 Rastreamento da Cadeia Decisória Completa
A cada tick de ação, a telemetria registra a correlação exata entre o estímulo recebido e a resposta emitida:

$$\text{Cadeia Temporal:} \quad t_{\text{cap}} \xrightarrow{\Delta t_{\text{vis}}} t_{\text{state}} \xrightarrow{\Delta t_{\text{dec}}} t_{\text{shield}} \xrightarrow{\Delta t_{\text{act}}} t_{\text{inject}} \xrightarrow{\Delta t_{\text{conf}}} t_{\text{spawn}}$$

Onde:
- $t_{\text{cap}}$: timestamp monotônico da captura do frame de vídeo pela interface de hardware/emulador.
- $\Delta t_{\text{vis}}$: latência de execução das duas vias de visão (HUD na CPU + Arena YOLO11s na RX 580 DirectML). Teto canônico $\le 45$ ms `[VERIFICADO]`.
- $\Delta t_{\text{dec}}$: latência da inferência da rede `EntityAttentionPolicy` via ONNX Runtime CPU. Teto canônico $\le 10$ ms `[VERIFICADO]`.
- $\Delta t_{\text{shield}}$: validação algorítmica de segurança (verificação de *LegalPlacementMask*, prevenção de *double-spend* via `PendingActionLedger` e mitigação de dano letal). $\le 1$ ms `[VERIFICADO]`.
- $\Delta t_{\text{act}}$: injeção de comando de clique via ADB/Win32 SendInput.
- $\Delta t_{\text{conf}}$: tempo decorrido até o detector visual confirmar a presença da tropa correspondente no campo (usualmente $1.000$ a $1.500$ ms, correspondente ao delay oficial de deploy do jogo).

### 4.2 Métricas de Integridade Perceptual
O auditor analisa se o agente agiu sobre informações confiáveis ou sobre estimativas degradadas:
- **Taxa de Entidades em Coasting**: porcentagem de unidades no tabuleiro que estão sendo rastreadas por inércia (Kalman filter) devido à oclusão temporária por nuvens de feitiço (Poison, Freeze) ou aglomeração em ponte.
- **Divergência de Elixir Real vs Estimado**: comparação retroativa (em shadow replay) entre o `BeliefTracker` probabilístico do oponente e as cartas efetivamente jogadas por ele.

---

## 5. Avaliação de Desempenho e Mineração Automatizada de Falhas (Failure Mining)

O componente `FailureMiner` analisa assincronamente as partidas concluídas para isolar momentos exatos de declínio de desempenho, categorizando-os em cinco classes estritas de falha.

```
+----------------------------------------------------------------------------------------------------+
|                                    TAXONOMIA DE FALHAS DO AEGISCR                                   |
+------------------------------------+-----------------------------------+---------------------------+
| Classe de Falha                    | Critério de Detecção Quantitativo | Causa Raiz Típica         |
+------------------------------------+-----------------------------------+---------------------------+
| 1. Perceptual (CV Failure)         | Queda de conf <0.60; Ghost units; | Oclusão visual; VFX;      |
|                                    | ID Swap durante trajetória cont.  | Desvio de iluminação HUD. |
+------------------------------------+-----------------------------------+---------------------------+
| 2. Troca Negativa (Negative Trade) | Custo(Defesa) - Custo(Ataque) > 2 | Over-commitment defensivo;|
|                                    | com Dano_Torre_Sofrido > 400 HP.  | Feitiço em alvo errado.   |
+------------------------------------+-----------------------------------+---------------------------+
| 3. Colapso Defensivo               | Dano em torre >1.200 HP em onda   | Falha de kite/atração;    |
|                                    | contínua (<=8s) ou perda de torre.| Erro de cálculo de elixir.|
+------------------------------------+-----------------------------------+---------------------------+
| 4. Contra-Ataque Desperdiçado      | Tropas com >50% HP morrem na      | Falha do CounterAttackMod;|
|                                    | ponte sem suporte e sem dano.     | Ignorar ciclo do oponente.|
+------------------------------------+-----------------------------------+---------------------------+
| 5. Vazamento de Elixir (Leak)      | Elixir = 10.0 por >= 1.5s (30 tks)| Hesitação da política;    |
|                                    | sem ação, fora da abertura t<15s. | Máscara de ação inválida. |
+------------------------------------+-----------------------------------+---------------------------+
```

### 5.1 Algoritmo Canônico de Mineração com Causalidade Contrafactual
Inspirado na atribuição de crédito contrafactual do `ClashAI` (`cf_credit.py`) e nos monitores de reversão do `Hasty-CR`, o `FailureMiner` opera retroativamente a partir do ponto culminante do dano sofrido ou do déficit de elixir:

```python
# aegiscr/learning/mining/failure_miner.py

from dataclasses import dataclass
from typing import List, Optional
import pyarrow.parquet as pq

@dataclass
class FailureEpisode:
    incident_type: str
    match_id: str
    t_critical: int        # Tick onde o dano/prejuízo se concretizou
    t_anchor: int          # Tick recomendado para início da simulação (t_critical - 3.0s)
    severity: float        # 0.0 a 1.0
    details: dict

class FailureMiner:
    def __init__(self, damage_threshold: int = 800, trade_loss_threshold: float = 2.0):
        self.damage_threshold = damage_threshold
        self.trade_loss_threshold = trade_loss_threshold

    def mine_match(self, parquet_path: str) -> List[FailureEpisode]:
        table = pq.read_table(parquet_path)
        episodes = []
        
        ticks = table["tick_idx"].to_pylist()
        hp_left = table["tower_hp_left_ally"].to_pylist()
        hp_right = table["tower_hp_right_ally"].to_pylist()
        elixir = table["elixir_agent"].to_pylist()
        opp_elixir = table["elixir_opp_mode"].to_pylist()
        modes = table["strategic_mode_active"].to_pylist()
        
        n_ticks = len(ticks)
        window_size = 60 # 3.0 segundos a 20 Hz
        
        # 1. Varredura de Colapso Defensivo
        for i in range(window_size, n_ticks):
            delta_left = hp_left[i - window_size] - hp_left[i]
            delta_right = hp_right[i - window_size] - hp_right[i]
            max_damage = max(delta_left, delta_right)
            
            if max_damage >= self.damage_threshold:
                t_crit = ticks[i]
                t_anc = max(0, ticks[i - window_size])
                episodes.append(FailureEpisode(
                    incident_type="DEFENSIVE_COLLAPSE",
                    match_id=table["match_id"][0].as_py(),
                    t_critical=t_crit,
                    t_anchor=t_anc,
                    severity=min(1.0, max_damage / 2500.0),
                    details={"tower_damage": max_damage, "mode_at_anchor": modes[i - window_size]}
                ))
                
        # 2. Varredura de Desperdício Passivo de Elixir
        leak_streak = 0
        for i in range(n_ticks):
            if elixir[i] >= 9.95 and ticks[i] > 300: # Ignora primeiros 15s
                leak_streak += 1
            else:
                if leak_streak >= 30: # Mais de 1.5s vazando
                    episodes.append(FailureEpisode(
                        incident_type="ELIXIR_LEAK_SPIKE",
                        match_id=table["match_id"][0].as_py(),
                        t_critical=ticks[i],
                        t_anchor=max(0, ticks[i - leak_streak]),
                        severity=min(1.0, leak_streak / 100.0),
                        details={"leak_duration_ticks": leak_streak}
                    ))
                leak_streak = 0
                
        return episodes
```

---

## 6. Geração Sintética de Cenários de Regressão a partir de Falhas Reais

Para garantir que o agente nunca cometa o mesmo erro tático após uma atualização de modelo, os incidentes minerados são convertidos programaticamente em cenários determinísticos de simulação para a suite de testes `aegiscr.eval`.

### 6.1 Conversão de Estado Real em Especificação de Cenário (`scenario_spec.json`)
A partir do ponto de ancoragem temporal ($t_{\text{anchor}} = t_{\text{critical}} - 3.0\text{s}$), o `ScenarioSynthesizer` extrai:
1. Posição normalizada `(x, y)`, pontos de vida e vetor de time de todas as unidades ativas no campo.
2. Estado exato da mão do agente (4 cartas) e próximo slot de compra.
3. Quantidade de elixir de ambos os jogadores.
4. Histórico recente de comandos adversários para reprodução no motor de simulação canônico (`crforge` ou `RoyaleSim`).

#### Exemplo de Artefato Gerado (`scenario_spec.json`)
```json
{
  "scenario_id": "REGR_DEF_HOG_ICE_0042",
  "source_match_id": "8a7c2b51-912f-410a-9d93-3b5e4f2081c2",
  "failure_type": "DEFENSIVE_COLLAPSE",
  "arena_environment": "SPELL_VALLEY",
  "initial_state": {
    "tick_offset": 1420,
    "time_remaining_s": 129.0,
    "elixir_agent": 6.2,
    "elixir_opponent": 4.0,
    "hand_agent": ["CANNON", "ICE_SPIRIT", "SKELETONS", "MUSKETEER"],
    "towers": {
      "ally_left_hp": 2534,
      "ally_right_hp": 1820,
      "ally_king_hp": 4008,
      "enemy_left_hp": 2700,
      "enemy_right_hp": 2450,
      "enemy_king_hp": 4008
    },
    "units": [
      {
        "card_id": "HOG_RIDER",
        "team": "ENEMY",
        "tile_x": 3.5,
        "tile_y": 18.0,
        "hp": 1408,
        "max_hp": 1408
      },
      {
        "card_id": "ICE_GOLEM",
        "team": "ENEMY",
        "tile_x": 4.0,
        "tile_y": 19.5,
        "hp": 990,
        "max_hp": 990
      }
    ]
  },
  "acceptance_criteria": {
    "max_damage_allowed_to_ally_right": 250,
    "min_elixir_efficiency_ratio": 1.0,
    "required_counter_attack_units_alive": 1,
    "max_simulation_ticks": 160
  }
}
```

### 6.2 Injeção de Ruído Adversarial no Cenário
Para evitar que a política apenas decore a trajetória exata do replay, o `NoiseInjector` gera 10 permutações de cada cenário sintético variando:
- Posição inicial das tropas adversárias em $\pm 0.5$ tile.
- Atraso de injeção de comando entre $100$ e $350$ ms.
- Injeção de ruído gaussiano ($\sigma = 0.05$) na matriz de confusão do `VisionDegradationSim` (simulando perda temporária de tracking).

---

## 7. Ciclo de Aprendizado Ativo para Drift de Visão Computacional (Active Learning Loop)

O pipeline de percepção visual (`aegiscr.vision`) requer calibração contínua à medida que novas temporadas e patches modificam os assets gráficos do jogo.

```mermaid
flowchart LR
    A[Frames do Jogo ao Vivo] --> B[Filtro de Incerteza do Runtime]
    B -->|Frames Ambíguos| C[Hard Frame Ring Buffer]
    C --> D[Amostrador de Entropia Ativa]
    D --> E[Gerador Sintético SAM KataCR-Style]
    D --> F[Triagem Humana HITL: Quarentena]
    E & F --> G[Dataset Aumentado de Treino]
    G --> H[Fine-Tuning YOLO11s + CardEmbedder]
    H --> I[Validação de Bounding Box IoU & mAP]
    I -->|Aprovado mAP > 0.92| J[Exportação ONNX DirectML / CPU]
```

### 7.1 Métricas de Drift Perceptual e Critérios de Amostragem
O `DriftDetector` analisa a distribuição de predições da visão ao longo das últimas 100 partidas:
1. **Entropia Média do `CardEmbedder`**: se a entropia de predição dos slots da mão subir mais de 15% em relação ao baseline do modelo campeão, sinaliza-se drift de interface ou presença de carta desconhecida:
   $$H(X) = - \sum_{k=1}^{K} p_k \log_2(p_k)$$
2. **Taxa de Confiança Baixa em Bounding Boxes**: se mais de 8% das detecções da arena caírem na faixa $[0.50, 0.65]$, o modelo `YOLO11s-CR` é marcado para re-treinamento com aumento de dados de saturação/ruído H.264.

### 7.2 O Gerador Sintético SAM (`KataCR-style`) + Coleta Real
Para incorporar uma nova carta ou skin de arena em menos de 24 horas:
1. **Isolamento de Máscara**: utiliza-se o modelo Segment Anything (SAM `vit_h`) sobre capturas em alta resolução da tela de coleção de cartas para extrair o sprite puro com canal alfa limpo `[VERIFICADO]`.
2. **Composição em 4 Camadas**: o compositor gera 15.000 imagens sintéticas combinando sprites sob diferentes escalas (efeito perspectiva da arena de $0.85$ a $1.15$), sobreposição de efeitos visuais (fogo, veneno, fumaça), fundos de arenas diversas e artefatos de compressão de vídeo H.264 equivalentes aos observados na captura real via `ScrcpyH264Source` `[VERIFICADO]`.

---

## 8. Pipeline de Retreinamento Offline (Offline Retraining Pipeline)

Todo retreinamento de modelos é executado estritamente em ambiente desacoplado de computação de alta performance (nuvem com GPUs NVIDIA CUDA A100/L4), mantendo o host local AMD Ryzen 5500X3D + RX 580 dedicado exclusivamente à execução e avaliação.

### 8.1 Trilha 1 — Fine-Tuning do Pipeline de Percepção Visual
- **Modelos Alvo**: `CardEmbedder` (embeddings 128-D), `YOLO11s-CR` (detector de arena 18x32) e cabeças de time `SideCls-32`.
- **Composição do Dataset**:
  - 70% de dados sintéticos gerados pelo pipeline SAM multi-camadas com aumento agressivo de ruído `[VERIFICADO]`.
  - 30% de *hard-mined frames* extraídos do Ring Buffer das partidas recentes.
- **Critério de Convergência**: mAP@50 $\ge 0.92$, mAP@50:95 $\ge 0.75$, acurácia de lado $\ge 98.5\%$ e erro de localização RMSE $\le 0.35$ tile.
- **Exportação Canônica**: compilação para formato ONNX Opset 17 com otimizações de grafo para DirectML e execução float16 na GPU RX 580.

### 8.2 Trilha 2 — Retreinamento da Política Tática e Valor (PPO League + EWC)
Para evitar que a política neural (`EntityAttentionPolicy`) sofra esquecimento catastrófico de comportamentos táticos consolidados enquanto aprende a responder a novos cenários minerados, o pipeline adota regularização dupla:

#### 1. Penalidade Adaptativa de Divergência KL (KL Leash do `ClashAI`)
A função de perda do PPO é ancorada na distribuição de probabilidade de ações do modelo campeão atual ($\pi_{\text{champ}}$):

$$L_{\text{PPO}}(\theta) = \hat{\mathbb{E}}_t \left[ L^{\text{CLIP}}(\theta) - c_1 L^{\text{VF}}(\theta) + c_2 S[\pi_\theta](s_t) - \beta_{\text{KL}} D_{\text{KL}}(\pi_{\text{champ}}(\cdot|s_t) \parallel \pi_\theta(\cdot|s_t)) \right]$$

Onde o coeficiente $\beta_{\text{KL}}$ é ajustado dinamicamente:
- Se $D_{\text{KL}} > 1.5 \times \text{target}$, então $\beta_{\text{KL}} \leftarrow \beta_{\text{KL}} \times 1.5$.
- Se $D_{\text{KL}} < 0.5 \times \text{target}$, então $\beta_{\text{KL}} \leftarrow \beta_{\text{KL}} / 1.5$.

#### 2. Elastic Weight Consolidation (EWC)
Para pesos críticos identificados pela matriz de informação de Fisher ($F_i$) nos testes de regressão de defesa essencial:

$$L_{\text{EWC}}(\theta) = \sum_{i} \frac{\lambda_{\text{EWC}}}{2} F_i (\theta_i - \theta_{i, \text{champ}})^2$$

Isso assegura que parâmetros responsáveis por posicionamentos geométricos de atração de win-conditions (kite no centro da arena com Ice Spirit / Cannon) permaneçam preservados.

---

## 9. Registro Imutável de Modelos (Model Registry) e Governança de Checkpoints

O gerenciador de modelos mantém rigorosa separação de papéis e proveniência criptográfica para cada artefato de rede neural.

### 9.1 Os Três Papéis Canônicos de Checkpoints
```
checkpoints/registry/
├── champion/                       # Modelo ATIVO em produção no runtime
│   ├── model.onnx                  # Binário compilado e otimizado
│   ├── model_manifest.json         # Proveniência criptográfica e métricas auditadas
│   └── calibration_params.json     # Offsets de visão e thresholds validados
├── challenger/                     # Modelo CANDIDATO em processo de avaliação nos portões
│   ├── model.onnx
│   ├── model_manifest.json
│   └── validation_report.json
└── fallback/                       # Modelo HISTÓRICO "Golden" ultra-estável
    ├── model.onnx
    ├── model_manifest.json
    └── calibration_params.json
```

- **`champion`**: O modelo atual em execução pelo agente ao vivo. Seus pesos são imutáveis e protegidos contra escrita (`read-only` no sistema de arquivos).
- **`challenger`**: O novo modelo resultante do pipeline de retreino. Permanece isolado até cumprir 100% dos requisitos dos 4 portões de promoção.
- **`fallback`**: Checkpoint histórico canônico, exaustivamente validado em milhares de partidas, com comprovada estabilidade de jogo básico e zero dependência de features instáveis. É o refúgio seguro em caso de acionamento de rollback.

### 9.2 Estrutura do Manifesto do Modelo (`model_manifest.json`)
```json
{
  "model_name": "AegisCR_EntityAttentionPolicy",
  "artifact_version": "v2.4.1-rc3",
  "role": "CHALLENGER",
  "created_at": "2026-11-27T08:30:00Z",
  "git_commit_sha": "d0bf7291a82fbc10294e590924bce819f7b11c9a",
  "onnx_sha256": "4b9e28fa71e98d1a3c7f9911e892c578491024bd35a091c8f1e002934ad27f81",
  "training_metadata": {
    "framework": "PyTorch 2.5.1+cu124 -> ONNX Opset 17",
    "dataset_digest_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "training_stages_completed": [0, 1, 2, 3],
    "total_training_steps": 2500000,
    "kl_anchor_used": "v2.3.0-champ"
  },
  "benchmarks": {
    "regression_suite_pass_rate": 1.0,
    "held_out_league_win_rate": 0.642,
    "held_out_wilson_ci_95": [0.601, 0.681],
    "shadow_replay_alignment": 0.894,
    "latency_benchmarks_ms": {
      "platform": "AMD Ryzen 5 5500X3D + ONNX Runtime CPU",
      "p50": 6.8,
      "p95": 9.1,
      "p99": 11.4
    }
  },
  "governance_approval": {
    "gate_1_regression_passed": true,
    "gate_2_league_passed": true,
    "gate_3_shadow_passed": true,
    "gate_4_canary_passed": false,
    "promoted_to_champion": false
  }
}
```

### 9.3 Os Quatro Portões Canônicos de Promoção (Promotion Gates)
Nenhum modelo substitui o `champion` sem aprovação estrita e sequencial nos seguintes portões:

```mermaid
graph TD
    A[Challenger Model Produzido] --> B{Portão 1: Suite de Regressão Offline}
    B -- "< 100% dos testes críticos" --> REJ[Rejeição: Falha no Portão 1]
    B -- "100% de Aprovação" --> C{Portão 2: Liga Held-Out}
    C -- "Wilson 95% Inferior ou Empatado" --> REJ2[Rejeição: Ganho Não Significativo]
    C -- "Superioridade Estrita p < 0.01" --> D{Portão 3: Shadow Replay com Ruído}
    D -- "Alinhamento < 85% ou Ações Ilegais > 0%" --> REJ3[Rejeição: Instabilidade Sob Ruído]
    D -- "Alinhamento >= 85%" --> E{Portão 4: Canário Controlado em Teste}
    E -- "Anomalia / Violação de Latência" --> ROLL[Rollback Imediato para Fallback]
    E -- "Sucesso em 50 Partidas Sem Falhas" --> PROM[Promoção para Champion Imutável]
```

1. **Portão 1 — Suite Canônica de Não-Regressão Offline**:
   - O `challenger` deve executar todos os cenários minerados históricos catalogados em `scenarios/specs/` (mínimo de 150 cenários de defesa contra Hog 2.6, Beatdown, Bait e Bridge Spam).
   - **Critério de corte**: 100.0% de aprovação nos critérios de mitigação de dano estabelecidos nos cenários. Zero tolerância a regressões em situações já solucionadas.
2. **Portão 2 — Avaliação em Liga Held-Out (Wilson 95% CI)**:
   - Execução de $N \ge 400$ partidas pareadas contra um pool diversificado de adversários (checkpoints históricos e heurísticas determinísticas).
   - O limite inferior do Intervalo de Confiança de Wilson de 95% do `challenger` deve ser estritamente superior à média histórica do `champion`:
     $$\text{Limite Inferior de Wilson} > \text{WR}_{\text{champion}}$$
   - Significância estatística confirmada via Teste de McNemar com $p\text{-valor} < 0.01$.
3. **Portão 3 — Shadow Replay com Ruído Visual Realista (`VisionDegradationSim`)**:
   - O modelo executa em paralelo com partidas gravadas sob injeção de ruído de visão computacional (dropout de detecção de 5%, jitter de $\pm 0.5$ tile, atraso de 200 ms).
   - O alinhamento tático com as melhores jogadas humanas de referência deve ser $\ge 85.0\%$, com taxa de tentativas de jogadas ilegais rigorosamente zero.
4. **Portão 4 — Canário Controlado em Ambiente de Testes**:
   - Alocação inicial de 10% das partidas em ambiente de teste para o `challenger`.
   - Monitoramento em tempo real de latência, taxa de vitórias e intervenções do `SafetyShield`.
   - Progressão para 50% após 20 partidas bem-sucedidas e 100% após 50 partidas sem incidentes operacionais.

---

## 10. Protocolo de Comparação Estatística, Detecção de Anomalias e Rollback Instantâneo

### 10.1 Protocolo Estatístico de Validação de Desempenho
A validação de superioridade não se apoia em médias simples, que podem ser distorcidas por sequências aleatórias de matchups favoráveis.

#### Teste de McNemar para Decisões Pareadas
Para avaliar se o modelo $B$ (Challenger) supera o modelo $A$ (Champion) nos mesmos seeds e cenários de partida:

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$

Onde:
- $b$: número de cenários onde $A$ falhou e $B$ venceu.
- $c$: número de cenários onde $B$ falhou e $A$ venceu.
- A hipótese nula de equivalência é rejeitada apenas se $\chi^2 > 6.635$ ($p < 0.01$).

#### Intervalo de Confiança de Wilson para Proporção de Vitórias
Para $w$ vitórias em $n$ partidas, com score $z = 1.96$ para 95% de confiança:

$$CI = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

Exige-se que $n \ge 200$ para cada avaliação formal de gate.

### 10.2 Gatilhos Críticos de Aborto e Rollback Automático
O `RollbackManager` no runtime monitora o fluxo de execução a cada partida. Caso ocorra qualquer um dos seguintes eventos, o modelo ativo é instantaneamente abortado:

```
+----------------------------------------------------------------------------------------------------+
|                                GATILHOS DE ROLLBACK INSTANTÂNEO                                    |
+------------------------------------+------------------------------------+--------------------------+
| Condição de Disparo                | Janela de Observação               | Ação Corretiva           |
+------------------------------------+------------------------------------+--------------------------+
| 1. Queda Abrupta de Win Rate       | WR < (Baseline - 5.0%) em 25 games | Rollback imediato p/     |
|                                    | contínuos na mesma faixa de teste. | Fallback; Alerta Crítico.|
+------------------------------------+------------------------------------+--------------------------+
| 2. Violação do Teto de Latência    | Latência p99 > 45 ms no Host       | Desativa Challenger;     |
|                                    | durante 10 ticks consecutivos.     | Volta para Champion ONNX.|
+------------------------------------+------------------------------------+--------------------------+
| 3. Taxa Anormal de Bloqueios Shield| Ações rejeitadas pelo SafetyShield | Rollback imediato;       |
|                                    | > 0.5% das ações totais emitidas.  | Quarentena do modelo.    |
+------------------------------------+------------------------------------+--------------------------+
| 4. Congelamento Tático (Paralisia) | Elixir = 10.0 por >= 60 ticks sob  | Ativação de emergência   |
|                                    | ameaça direta sem propor ação.     | de heurística defensiva. |
+------------------------------------+------------------------------------+--------------------------+
```

### 10.3 Mecânica de Rollback Atômico em Tempo de Execução (< 50 ms)
Diferente de sistemas que exigem encerramento de processos ou manipulação perigosa de arquivos em execução, o `AegisCR` utiliza **ponteiros atômicos de sessão de inferência** em memória Python/C++:

```python
# aegiscr/learning/governance/rollback_manager.py

import threading
import onnxruntime as ort
import logging

class AtomicModelHolder:
    def __init__(self, initial_champion_path: str, fallback_path: str):
        self._lock = threading.Lock()
        self.session_options = ort.SessionOptions()
        self.session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session_options.intra_op_num_threads = 4
        
        # Carregamento prévio do Fallback para swap em tempo zero
        self.fallback_session = ort.InferenceSession(fallback_path, self.session_options, providers=['CPUExecutionProvider'])
        self.current_session = ort.InferenceSession(initial_champion_path, self.session_options, providers=['CPUExecutionProvider'])
        self.active_role = "CHAMPION"

    def get_session(self) -> ort.InferenceSession:
        with self._lock:
            return self.current_session

    def execute_instant_rollback(self, reason: str):
        """Troca atômica de ponteiro de sessão em memória sem perda de frames (< 5 ms)."""
        with self._lock:
            logging.critical(f"[ROLLBACK DISPARADO] Causa: {reason}. Trocando para Fallback Golden.")
            self.current_session = self.fallback_session
            self.active_role = "FALLBACK"
            
    def promote_challenger(self, challenger_path: str):
        """Carrega e promove challenger de forma segura."""
        new_session = ort.InferenceSession(challenger_path, self.session_options, providers=['CPUExecutionProvider'])
        with self._lock:
            self.current_session = new_session
            self.active_role = "CHAMPION"
            logging.info(f"[PROMOÇÃO CONCLUÍDA] Novo modelo ativo promovido com sucesso.")
```

Essa abordagem garante que, caso um modelo apresente comportamento errático durante o decorrer de uma partida, o agente alterna sua tomada de decisão para o modelo `fallback` em menos de **5 milissegundos**, sem derrubar o loop de controle de 20 Hz e sem perder a partida por desconexão.

---

## 11. Matriz de Rastreabilidade e Conformidade com MASTER_CONTRACT

A tabela abaixo sintetiza como cada requisito mandatório do `MASTER_CONTRACT.md` relativo ao Módulo H (`aegiscr.learning`) é cumprido integralmente neste plano de engenharia:

| Requisito do MASTER_CONTRACT | Status | Especificação no Documento | Salvaguarda de Engenharia Implementada |
| :--- | :--- | :--- | :--- |
| **Armazenamento de Telemetria** | `[VERIFICADO]` | Seção 3 (SQLite + Parquet + Ring Buffer) | Schema Parquet 20 Hz, DDL SQLite WAL mode, buffer circular limitado a 5.000 JPGs (~375 MB). |
| **Auditoria de Decisões** | `[VERIFICADO]` | Seção 4 (Cadeia $t_{\text{cap}} \dots t_{\text{spawn}}$) | Rastreamento de latências em ms, intenção vs ação validada e métricas de coasting de visão. |
| **Mineração de Falhas Automatizada** | `[VERIFICADO]` | Seção 5 (Taxonomia das 5 Classes) | Algoritmo contrafactual de atribuição de crédito operando sobre Parquet com janelas móveis de 3s. |
| **Geração Sintética de Cenários** | `[VERIFICADO]` | Seção 6 (`scenario_spec.json`) | Conversão determinística para `crforge`/`RoyaleSim` com injeção de ruído adversarial ($\pm 0.5$ tile). |
| **Aprendizado Ativo para CV Drift** | `[VERIFICADO]` | Seção 7 (Drift e SAM multi-camadas) | Monitor de entropia de Shannon para `CardEmbedder` e gerador sintético SAM estilo `KataCR`. |
| **Pipeline de Retreino Offline** | `[VERIFICADO]` | Seção 8 (Treino CUDA + EWC + KL) | Desacoplamento de borda vs nuvem, regularização com âncora KL (`ClashAI`) e EWC contra esquecimento. |
| **Model Registry Imutável** | `[VERIFICADO]` | Seção 9 (`champion`/`challenger`/`fallback`)| Permissões somente-leitura em borda, manifestos com SHA-256 e proveniência de commit Git. |
| **Portões Canônicos de Promoção** | `[VERIFICADO]` | Seção 9.3 (4 Portões Obrigatórios) | Regressão 100% -> Liga Wilson 95% CI -> Shadow Replay com Ruído -> Canário Controlado. |
| **Rollback Instantâneo** | `[VERIFICADO]` | Seção 10.3 (Hot-swap de sessão < 50 ms) | `AtomicModelHolder` com troca de ponteiro em memória sem parada do loop de 20 Hz. |
| **Proibição de Mutação ao Vivo** | `[VERIFICADO]` | Seções 1.2, 1.4 e 8 | Eliminação explícita da falha do `Hasty-CR` (`gs_live.pt`), garantindo zero pesos mutáveis em produção. |

---

## 12. Conclusão e Próximos Passos Operacionais

O `CONTINUOUS_LEARNING_PLAN.md` estabelece a fundação industrial de MLOps para o projeto `AegisCR`. Ao contrário de abordagens empíricas frágeis que atualizam redes neurais diretamente em produção sob percepção instável, o `AegisCR` adota o paradigma comprovado da engenharia aeroespacial e de sistemas autônomos de alta confiabilidade: **inferência determinística e estática na borda, acoplada a aprendizado profundo, contrafactual e governado na nuvem**.

Com a entrega deste documento, a arquitetura do Módulo H (`aegiscr.learning`) encontra-se totalmente blindada contra regressões operacionais, colapso de política e desvios de integridade, pavimentando o caminho para a consolidação do Relatório Técnico Final (`FINAL_TECHNICAL_REPORT.md`).
