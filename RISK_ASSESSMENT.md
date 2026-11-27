# Análise de Riscos, Limitações e Dependências — Projeto `AegisCR`

> **Escopo:** Etapa 7 do planejamento de engenharia do projeto autônomo **`AegisCR`** (Agente Autônomo Modular de Visão, Estado e Estratégia para Clash Royale).  
> **Base factual:** 100% ancorado nas auditorias verificadas em código dos 8 projetos de referência (`ClashAI`, `ClashRoyaleBuildABot`, `cr-memory-reader`, `crforge`, `Hasty-CR`, `KataCR`, `RoyaleGym`, `RoyaleBot`), nos artefatos `runs/live_logs`, `start_royale_ai.ps1`, 6 `.zip` e snapshot real do hardware local.  
> **Legenda de evidência:** `[VERIFICADO]` (confirmado em código, logs, testes ou queries do host), `[DOCUMENTADO]` (apenas em README/docs/relatórios sem re-execução local), `[HIPÓTESE]` (inferência técnica fundamentada), `[DESCONHECIDO]` (dado ausente).

---

## 1. Taxonomia de Classificação de Riscos

Todo risco, limitação e dependência identificado para o `AegisCR` é classificado rigorosamente em três níveis operacionais:

1. **Nível I — Problemas Solucionáveis por Engenharia:** defeitos, gargalos de arquitetura, bugs de contrato, acoplamento de schema e limitações de software que podem ser eliminados deterministicamente com design modular, validação automatizada e testes de regressão.
2. **Nível II — Problemas Parcialmente Solucionáveis (Mitigáveis):** fontes estruturais de ruído, *domain shift*, sim-to-real gap, incerteza perceptual e generalização de meta onde engenharia rigorosa reduz substancialmente a taxa de falha, mas nunca atinge erro zero.
3. **Nível III — Limitações Externas / Estruturais:** restrições impostas pelo protocolo/servidor do jogo (informação imperfeita), física de latência de deploy (~1,0 s), hardware local disponível, atualizações arbitrárias de terceiros e barreiras legais/contratuais (Termos de Serviço e regras de plataforma).

---

## 2. Análise Profunda das 11 Dimensões Obrigatórias de Risco

### Dimensão 1 — Limitações de Acesso aos Dados do Jogo
- **Classificação:** **Nível III (Limitação Externa / Estrutural)** na origem (fog-of-war + ausência de API oficial em tempo real + proibição de leitura de memória), com mitigação **Nível II** via simuladores determinísticos e visão computacional.
- **Evidência auditada:**
  - `cr-memory-reader` (`x86_64/My Own Findings.md:670-674` `[DOCUMENTADO]`) demonstrou que mesmo dentro do cliente local o servidor **não transmite** o deck inicial, a mão nem a próxima carta do oponente (`[-1,-1,-1,-1]`, `server_hidden`), revelando cartas inimigas somente quando jogadas ou ao final da partida; além disso, o feed espectador (`20941`) sofre atraso intencional de servidor de **~30 ticks (~1,53 s P50)** (`L599-627` `[DOCUMENTADO]`).
  - `cr-memory-reader` (`deploy/hook_raw_capture.js:117-155`, `x86_64/tools/native-stream/cr_arm_entity_stream.c:144-168` `[VERIFICADO]`) e `Hasty-CR` (`scripts/gamestate/native/hcr_reader.c:74-134` `[VERIFICADO]`) só obtêm estado estruturado interno usando root ADB (`/proc/<pid>/mem`) ou Frida em servidor privado (`nullsroyale.rel.free`), enquanto o cliente oficial reinicia ao anexar Frida (`cr-memory-reader/x86_64/内存读取技术指南.md:34` `[DOCUMENTADO]`).
  - Para simulação offline de máxima fidelidade, `crforge` (`build.gradle.kts:16-39`, `tables/src/main/java/org/crforge/tables/TableBuild.java:21-35` `[VERIFICADO]`) exige fornecimento externo dos assets do cliente (`-Pcrforge.assetSource` para versão `16.635.8`/`16.635.13`); sem eles, o build de tabelas e testes não roda.
- **Implicação no `AegisCR`:** proibição absoluta de leitura de memória, Frida, hooking ou decriptação de tráfego. O `aegiscr.sim` adota `CrForgeAdapter` (condicionado à disponibilidade legal dos assets) com fallback explícito em `RoyaleSimAdapter` (`royalesim==0.1.55`, já instalado em `RoyaleBot/.venv` sem exigir extração manual `[VERIFICADO]`), enquanto `aegiscr.capture` + `aegiscr.vision` operam exclusivamente sobre frames visuais em ambientes autorizados.

### Dimensão 2 — Mudanças de Balanceamento e Novas Cartas, Evoluções e Heróis
- **Classificação:** **Nível III** (ocorrência contínua externa) + **Nível II** (absorção por pipeline de atualização e arquitetura agnóstica a deck).
- **Evidência auditada:**
  - Em `RoyaleBot/runs/yolo11_v3`, a expansão do jogo para evoluções e heróis exigiu saltar de 201 para **267 classes** e ainda deixou 7 classes especiais sem mapeamento no `Yolo11UnitDetector` (`barbarian-launcher`, `party-hut`, `ronin`, `royal-chef`, etc.) `[VERIFICADO]`.
  - Em `ClashAI`, a adição de uma única carta nova (`minion_giant`) obrigou a introduzir `APPENDED_CLASSES` + `grown_rows()` em `pipeline/vocab.py:69-88` e `CARD_STANDINS` em `pipeline/dataset_gen.py:63-72` para não invalidar checkpoints anteriores `[VERIFICADO]`.
  - Em `ClashAI/scratchpad/gauntlet/L68/selfplay/loadable_decks.json` `[VERIFICADO]`, apenas **183 dos top-1000 decks** do censo (17,05% dos lados) eram carregáveis no `RoyaleSim` devido à ausência de cartas/evoluções/heróis recentes; e `RoyaleSim` avaliado em `RoyaleGym` cobre 76 cartas básicas + 1 herói sem evoluções/campeões medidos `[DOCUMENTADO]`.
  - No `crforge`, atualizações de versão exigem re-extração de tabelas (`crforge-data.lock`) e o motor é fail-closed: `425/946` action rows modeladas (`docs/battle-core.md:241` `[DOCUMENTADO]`) e `GoblinQueen_SpawnAbility` recusada (`ReplayScenario.java:1062-1080` `[VERIFICADO]`).
- **Mitigação no `AegisCR`:**
  1. Política `EntityAttentionPolicy` totalmente parametrizada por **atributos contínuos + embeddings extensíveis (`grown_rows`)** em vez de slots fixos de um deck (eliminando a prisão ao Hog 2.6 verificada em `KataCR` e `RoyaleBot`).
  2. `CardEmbedder` por aprendizado métrico 128-D (estilo `CRBAB/card_detector.py:114-159` `[VERIFICADO]`): adicionar nova carta requer apenas incluir novo vetor de referência, sem retreinar a rede de classificação de mão.
  3. Pipeline de visão com gerador sintético em camadas (estilo `KataCR/build_dataset/generator.py` `[VERIFICADO]`) + coleta de hard-examples (`--collect-frames`) para incorporar novas tropas em horas, não semanas.
  4. Catálogo versionado (`aegiscr/data/catalog.json` com SHA-256 validado no startup) e política fail-closed para classes desconhecidas (`UNKNOWN_UNIT`, nunca fallback silencioso para `"Knight"`).

### Dimensão 3 — Alterações na Interface (UI, HUD, Arenas, Skins e Efeitos Visuais)
- **Classificação:** **Nível II (Parcialmente Solucionável / Mitigável)** para variações de layout/resolução/idioma; **Nível III** para redesigns súbitos da Supercell.
- **Evidência auditada:**
  - `ClashRoyaleBuildABot` exigiu recalibração manual de 4 arquivos (`device_screen.py`, `screenshot.py`, `unit_detector.py`, `screen_detector.py`) apenas para migrar do emulador padrão para MuMu 720×1280 sem notch e PT-BR (`"Restante:"`) `[VERIFICADO]`.
  - `KataCR` exigiu recalibração de `part1_2.22`/`part2_2.22` + perfil `1.78` (`constant.py:47-73`) e keywords PT-BR no `paddle_ocr.py:80-140` `[VERIFICADO]`.
  - `ClashAI` (`icebow/src/clashrl/actions.py:53-146` `[VERIFICADO]`) demonstrou que um retângulo afim simples introduz erro de **3–4 tiles** sob a perspectiva 3D da arena, resolvido por `BoardWarp` linear por partes ancorado em torres/rio/bordas.
  - Em `RoyaleBot/runs/live_logs/` (`Referencias/runs/live_logs/`, 4 de 8 arquivos `[VERIFICADO]`), detecções falsas em menu/lobby dispararam jogadas fora de batalha; em `CRBAB/tower_hp_reader.py:127-137` `[VERIFICADO]`, baselines rígidos (`3052/4824`) bloqueiam HPs legítimos `<1000` em contas de níveis diferentes.
- **Mitigação no `AegisCR`:** calibração geométrica declarativa por perfil de resolução + `BoardWarp` ancorado em marcos da arena; `TowerHPReader` calibrado dinamicamente nos primeiros `t = 0..3 s` para níveis 1–16 (sem constantes hardcoded); classificador multi-evidência de estado de tela (HUD + barra de elixir + relógio + histerese `BATTLE_EXIT_GRACE`); zero dependência de strings de idioma único (priorizar ícones, formas e dígitos CTC sobre palavras como `"Time Left"`/`"Restante"`).

### Dimensão 4 — Latência de Processamento, Captura e Execução
- **Classificação:** **Nível III** na latência intrínseca do jogo (**~1,0 s / 20 ticks** de fila de deploy medida em `crforge` `PLAY_DELAY_TICKS=20` `[VERIFICADO]` e `cr-memory-reader/README.md:75` `[DOCUMENTADO]`, somada a RTT de rede totalizando **~1,0–1,5 s**); **Nível I** na latência de captura, inferência e despacho local.
- **Evidência auditada:**
  - **Orçamento de latência real verificado no hardware local (Ryzen 5 5500X3D + RX 580 DirectML):**
    - `KataCR` local: `>240–500 ms/step` devido ao bug `StateBuilder._find_text_info` rodando PaddleOCR na arena inteira todo frame (~150–250 ms CPU), dual YOLOv8l (334 MiB FP32) + 4 crashes `WHEA-Logger Event ID 18` na RX 580 (`RoyaleBot/docs/ENGINEERING_LOG.md:134` `[DOCUMENTADO]`), + `StARformer_3L` em JAX CPU + `adb exec-out screencap` `[VERIFICADO]`.
    - `Hasty-CR`: `adb screencap` custava `117–406 ms` (`run.ps1:114-118` `[DOCUMENTADO]`), enquanto Win32 `PrintWindow` caiu para **`4,23 ms`** (`studio/capture.py:42-47` `[DOCUMENTADO]`).
    - `CRBAB` + `RoyaleBot` local (`debug/bot.log` + `crbab_*.jsonl`, 76 partidas `[VERIFICADO]`): pipeline de visão nativo CRBAB = `29,7 ms` CPU; `YOLO11s v3` DirectML = **`32,83 ms`** (vs `91,49 ms` CPU) + HUD CTC/Card `~9,9 ms` CPU + política `6,9 ms` mediana (`p95 = 8,4 ms`, mas `max = 3.418,2 ms` em spikes GC/OS!) -> média efetiva **`17,1 FPS` (~58 ms/frame)**; atuação via `adb shell input tap` encadeado acrescenta ~150–350 ms `[HIPÓTESE]`.
    - Race condition verificada em `CRBAB/emulator.py:284-292` (frames SD e HD sem lock) e dupla inferência redundante de timer/elixir (`screen_detector.py` + `state_reader.py`) `[VERIFICADO]`.
- **Mitigação no `AegisCR`:**
  1. Orçamento rígido de pipeline local: captura Win32 `PrintWindow`/scrcpy H.264 contínuo (`≤ 8 ms`) + Fast HUD ONNX CPU (`≤ 10 ms`) + Arena `YOLO11s-CR` DirectML com cabeça `belong` nativa (`≤ 35 ms`, sem `side_cls` em série e sem PaddleOCR) + `EntityAttentionPolicy` ONNX CPU (`≤ 10 ms`) = **~55–65 ms ponta-a-ponta** (~15–18 Hz constantes, sem saturar VRAM/TDP da RX 580).
  2. **Compensação obrigatória do atraso de 1,0–1,5 s:** `PendingActionLedger` (evita double-spend durante o voo do comando) + dead-reckoning cinemático (inspirado em `ClashAI/pipeline/extrapolate.py:1-56` `[VERIFICADO]`) + treino de RL **com `command_delay_ticks = 20..26` ativado no simulador** (corrigindo a omissão verificada em `RoyaleBot/train.py`).

### Dimensão 5 — Erros e Ruídos de Visão Computacional
- **Classificação:** **Nível II (Parcialmente Solucionável / Mitigável)** para oclusão por VFX, partículas de feitiços e enxames; **Nível I** para erros de engenharia (fallback silencioso para `Knight`, ausência de tracking de ID, desalinhamento SD/HD).
- **Evidência auditada:**
  - `ClashAI/pipeline/obs_contract.py:547-557` `[VERIFICADO]` mediu em produção taxas reais de erro de detector YOLO: `recall = 0,855`, `precision = 0,886`, erro mediano de posição `0,45 tiles`, `unknown_team = 0,25`, `wrong_team = 0,15` (tropas/prédios) e **`0,40` (feitiços)**.
  - `KataCR` (`UPDATE_LOGS.md:239,245` `[DOCUMENTADO]`): dual YOLOv8l (150 classes) alcançou `AP@50 = 0,846` (`v0.7.11`) e `0,843` (`v0.7.12`), com `recall = 0,797` — isto é, **~20% das instâncias ainda são perdidas por frame**.
  - `CRBAB` (`docs/bot-state.md:42` `[DOCUMENTADO]`): `units_tiles.onnx` teve apenas `79% recall / 91% precisão` *em frames sintéticos*.
  - `RoyaleBot` (`decks.py:246-256`, `bridge.py:585,607-631` `[VERIFICADO]`): mapeava qualquer classe desconhecida/padding ou barra órfã para **`"Knight"`**, não mantinha `uid` persistente entre frames e assumia `hp_frac = 1.0` na ausência de barra — causando **483 `enemy_plays` fantasma** em logs iniciais (`Referencias/runs/live_logs/`) `[VERIFICADO]`.
- **Mitigação no `AegisCR`:** `ArenaByteTracker` (Kalman + Húngaro em coordenadas `18×32`, votação temporal com fade e coasting de `0,5 s` + memória de offset de barra ocluída estilo `KataCR/StateBuilder` `[VERIFICADO]`), **Uncertainty & Confidence Gate** (`UNKNOWN_UNIT` com confiança explícita no token de entidade, proibindo mapeamento silencioso para `Knight`), cabeça nativa de lado (`padding_belong`) e treinamento obrigatório sob `VisionDegradationSim` calibrado na matriz de confusão medida do próprio detector do `AegisCR`.

### Dimensão 6 — Incerteza Estrutural sobre Elixir e Mão/Ciclo Inicial do Adversário
- **Classificação:** **Nível III (Limitação Externa / Estrutural)** na informação oculta inicial (4 cartas iniciais + 4 na fila são criptograficamente inacessíveis até serem jogadas `[DOCUMENTADO]` em `cr-memory-reader/x86_64/My Own Findings.md:670-674`), combinada com **Nível II** na manutenção do tracking ao longo da partida.
- **Evidência auditada:**
  - `cr-memory-reader/x86_64/My Own Findings.md:635,652` `[DOCUMENTADO]` e `ClashAI/pipeline/opp_elixir_count.py:21-29` `[VERIFICADO]` evidenciam duas fontes críticas de erro na estimação pública: (a) filhos invocados (Bruxa, Cabana, Golem, Skeleton Barrel) e enxames geram dupla contagem se cada spawn for cobrado; (b) feitiços instantâneos sem corpo (Zap, Fireball, Arrows, Log, Poison), Mirror (+1 elixir), Elixir Collector e payouts de Elixir Golem causam deriva para cima no contador.
  - `RoyaleGym` (`royalegym/obs.py:2836-2850,4464-4510` `[VERIFICADO]`) continha vazamento de `STATUS_INVISIBLE`/`STATUS_HIDDEN` inimigos (violando fog-of-war real).
  - `crforge` (`SeatView.java:45-250`, `ElixirCount.java`, `EnemyCycle` `[VERIFICADO]`) e `ClashAI` (`opp_elixir_count.py`, `opponent_hand_v2.py` `[VERIFICADO]`) provam que o rastreamento causal com **re-base automático** (se o adversário jogar carta de custo `C > est`, ajusta piso para `C`), filtro de spawns por `max_hp`/janela temporal e marcação explícita `certified=False` mantém erro limitado sem inventar certeza.
- **Mitigação no `AegisCR`:** `BeliefTracker` representa o elixir inimigo como intervalo probabilístico `[min, mode, max]` com re-base causal, deduplicação multi-corpo/spawn e slots `UNKNOWN` na fila de ciclo FIFO de 8 cartas; na camada neural (`EntityAttentionPolicy`), as flags `opp_elixir_conf` e `card_revealed` informam explicitamente a incerteza, enquanto no treino RL o crítico privilegiado (`OtherSeat`) pode usar o estado completo mantendo o ator 100% `require_fair` (estilo `crforge/Fields` `[VERIFICADO]`).

### Dimensão 7 — Sim-to-Real Gap
- **Classificação:** **Nível II (Parcialmente Solucionável / Mitigável)** — é o principal fator de risco técnico comprovado em toda a auditoria.
- **Evidência auditada:**
  - **Colapso empírico no `RoyaleBot` `[VERIFICADO]`:** `league_hog26_g1` obteve **`56,0%`** (`140W-56D-104L`, score corrigido em `crowns_at_script_end`, `58,7%` não corrigido) em 300 ghosts no `RoyaleSim`, mas caiu para **`0W-15L` (`0%`)** no `live.py` (`results.csv`) e apenas **`2` vitórias prováveis contra `67` derrotas** (7 empates) nas **76 partidas** `crbab_*.jsonl` (com **52,0% das jogadas feitas com `<= 3` elixir** vs ~5% em jogadores profissionais) `[VERIFICADO]`.
  - **Divergência física do `RoyaleSim` `[DOCUMENTADO]`:** `RoyaleBot/docs/HANDOFF.md:154-155` e `GHOST_BASELINE.md:25` mediram que, mesmo reproduzindo 99,5% das jogadas reais em 200 replays `IL_Replay`, o resultado final do `RoyaleSim` só concorda com o jogo real em **59,5% (119/200)** — uma divergência estrutural de **~40,5%**.
  - **Bug de fidelidade no `Hasty-CR/sim` `[VERIFICADO]`:** zero medição contra o jogo real (`calibration/differential_report.json`: `real_measurements: 0`), deadlock de chargers e bug crítico de **4 coroas** (`sim/match.py:799-802`) distorcendo o PPO.
  - **Diferença de fidelidade do `crforge` `[VERIFICADO]`:** **100,0%** de concordância tick-a-tick em **20.763/20.763 batalhas reais** (`origin/badges:score-16.635.8.json`) e 1.168/1.168 `diagnostic_match` locais.
  - **Efeito da incompatibilidade treino ↔ inferência (`RoyaleBot` `[VERIFICADO]`):** `obs_noise.py` aplicava ruído i.i.d. sem correlação temporal, `train.py` não ativava `command_delay_ticks`, e `play_via_crbab.py` sobrescrevia a política com `_smart_act` criando estados *out-of-distribution* para o ator PPO.
- **Mitigação no `AegisCR`:**
  1. Adotar `crforge` como gêmeo digital primário de física (eliminando a divergência de ~40,5% do `RoyaleSim` quando os assets estiverem configurados).
  2. Construir `VisionDegradationSim` com **ruído temporalmente correlacionado** (dropouts em rajada, latência 150–400 ms, jitter de caixa, erro de lado persistido pelo tracker, `UNKNOWN_UNIT`, ruído de barra de HP e `command_delay_ticks=20..26`) calibrado em gravações reais.
  3. **Disciplina de 4 ambientes separados em `aegiscr.eval`:** nunca reportar win rate de simulação limpa como proxy de jogo real; exigir progressão sequencial **Sim Limpo → Sim com `VisionDegradationSim` → Shadow Replay (vídeo real) → Validação Real controlada**.

### Dimensão 8 — Limitações de Hardware Local e Dependência de Nuvem
- **Classificação:** **Nível III (Limitação Externa / Estrutural)** de hardware local, mitigável operacionalmente (**Nível I**) por arquitetura híbrida *Cloud Training + Local ONNX Inference*.
- **Evidência auditada (snapshot verificado do host `[VERIFICADO]`):**
  - **SO:** Windows 10 Pro (Build 19045 — docs do `RoyaleBot` citam incorretamente Windows 11).
  - **CPU:** AMD Ryzen 5 5500X3D (6c/12t, 3001 MHz) — bom para inferência CPU leve (`4–7 ms`) e simulação moderada, porém limitado a ~3k passos/min em PPO local (`RoyaleBot/README.md:112` `[DOCUMENTADO]`).
  - **GPU:** AMD Radeon RX 580 2048SP (**8 GB VRAM reais** no registro 64-bit, `DirectML` via `onnxruntime-directml==1.24.4`, **sem CUDA e sem ROCm no Windows**, `torch.cuda.is_available() == False`) — executa `YOLO11s` 640px em `32,83 ms` (`[VERIFICADO]`), mas modelos pesados em paralelo (2× YOLOv8l) provocaram **4 crashes de hardware `WHEA-Logger Event ID 18`** (`RoyaleBot/docs/ENGINEERING_LOG.md:134` `[DOCUMENTADO]`).
  - **RAM e Disco:** **15,89 GB RAM** (~7,79 GB livres no snapshot) e **~160,4 GB livres** (`115,94 GB` em `C:` + `44,45 GB` em `D:`) — insuficiente para carregar shards BC descomprimidos de 27–72 GB (como em `ClashAI/pipeline/train_gen.py:139` ou cache completo de `IL_Replay` `[VERIFICADO]`) ou rodar múltiplos workers pesados simultâneos com o emulador.
- **Mitigação no `AegisCR`:**
  1. **Separação estrita Treino (GPU CUDA Cloud: L4/A10G/A100) vs Inferência (Host Local ONNX DirectML + CPU):** zero treinamento pesado local.
  2. **Runtime unificado único (`onnxruntime-directml`):** banir coexistência de PyTorch + JAX + PaddlePaddle no loop live (causa do consumo excessivo de RAM/CPU no `KataCR` `[VERIFICADO]`).
  3. **Limitação de threads e duty-cycle térmico:** `intra_op_num_threads=4`, `allow_spinning=0` (padrão validado em `CRBAB/onnx_model.py:64-70` `[VERIFICADO]`), modelo único leve `YOLO11s-CR` (~38 MB) com pacing configurável para impedir sobrecarga térmica/`WHEA-18` na RX 580, e datasets locais em streaming/Parquet comprimido com teto rígido de disco (`<= 25 GB`).

### Dimensão 9 — Dificuldade de Generalização entre Decks, Metas e Perfis de Adversários
- **Classificação:** **Nível II (Parcialmente Solucionável / Mitigável)**.
- **Evidência auditada:**
  - `KataCR` (`StARformer_3L`) ficou restrito a **1 deck (Hog 2.6) vs 1 oponente (Golem AI)**, sofrendo *covariate shift* severo em partidas reais (`-4,7 ± 3,1` upstream `[DOCUMENTADO]`, `-2,87` em 3 partidas locais `[VERIFICADO]`).
  - `RoyaleBot` (`league_hog26_g2`) regrediu de `56,0%` (`g1`) para `44,2%` (`g2`) após 2M passos extras de liga (`runs/ghost_eval/*.jsonl` `[VERIFICADO]`), e `Hasty-CR` (`gs_v3_best.pt`) regrediu de `70%` para `5-11` (`31%`) quando perdeu diversidade/ancoragem (`audit_sims.md` `[VERIFICADO]`).
  - `ClashAI` demonstrou que generalização multi-deck exige: (a) representação por identidade de carta (sem one-hot fixo de slots de um deck), (b) amostragem ponderada por `1/sqrt(n_rows)` entre decks (`train_gen.py:14-15`), (c) liga PFSP com mistura de snapshots passados + exploiters + randomização de estilos de oponente (`aggression`, `lane_bias`, `temperature`, `spell_delay`, `bank` em `adaptive_opponents.py:12-18`), e (d) âncora KL adaptativa ao clone humano (`rl_royale.yaml:113-118`) `[VERIFICADO]`.
- **Mitigação no `AegisCR`:** arquitetura `EntityAttentionPolicy` (ponteiro de carta agnóstico a deck), `OpponentProfiler` com decaimento exponencial para adaptação *in-match* a adversários não estacionários, liga PFSP multi-deck com âncora `[0]` imutável, seleção minimax (estilo `Hasty-CR`) e validação em pool *held-out* de decks/oponentes nunca vistos no treino.

### Dimensão 10 — Compatibilidade e Acoplamento entre Módulos
- **Classificação:** **Nível I (Solucionável por Engenharia)**.
- **Evidência auditada (falhas reais de acoplamento encontradas em 6 dos 8 repositórios `[VERIFICADO]`):**
  1. **`RoyaleBot/play_via_crbab.py:241-258`:** **5 nomes de cartas incorretos** (`"WallBreakers"`, `"SkeletonBarrel"`, `"FlyingMachine"`, `"DartGoblin"`, `"Guards"`) jamais davam match contra o catálogo interno do `RoyaleSim` (`"Wallbreakers"`, `"SkeletonBalloon"`, `"DartBarrell"`, `"BlowdartGoblin"`, `"SkeletonWarriors"`), desabilitando silenciosamente defesas contra essas cartas `[VERIFICADO]`.
  2. **`start_royale_ai.ps1:14-25` e `RoyaleBot/decks.py:6-10`:** 7 caminhos absolutos hardcoded quebraram imediatamente quando os projetos foram movidos para `Referencias/` `[VERIFICADO]`.
  3. **`cr-memory-reader/deploy/run_raw_capture.py:37-56` vs `hook_raw_capture.js:201-222`:** refatoração do schema de mensagens deixou `entities = {}` vazio e quebrou o visualizador silenciosamente `[VERIFICADO]`.
  4. **`ClashAI`:** 18/26 arquivos duplicados entre `icebow/` e `hogeq/`, 7 imports quebrados no `clashrl/sim` legado, e `tools/build_degraded.py` removido com teste ainda falhando `[VERIFICADO]`.
  5. **`CRBAB`:** diffs locais que quebram 4 arquivos de teste upstream (`FakeStateReader.run` sem `hd_image=`, etc.) e `Protocol StateSource` violado (`bot.py:66,230`) `[VERIFICADO]`.
  6. **`RoyaleBot/train.py:59`:** `gamma=0.995` no shaping potencial vs `0.997–0.999` no PPO, quebrando a invariância matemática de Ng et al. `[VERIFICADO]`.
- **Mitigação no `AegisCR`:**
  1. **Vocabulário único canônico (`CanonicalCardID`)** tipado por enum/registry com teste unitário obrigatório validando 100% de bijeção entre `Vision`, `State`, `CrForgeAdapter`, `RoyaleSimAdapter` e `Decision` — qualquer string fora do catálogo falha no CI em build time.
  2. **Contratos versionados via Pydantic/msgspec (`schema_version`)** entre `capture -> vision -> state -> decision -> runtime`, com `extra="forbid"`, validação de checksum SHA-256 nos artefatos de modelo/catálogo e zero paths absolutos hardcoded.
  3. **CI estrito** (`ruff`, tipagem estática, `pytest` com testes de contrato ponta-a-ponta e proibição de `assert ... or True` como encontrado em `RoyaleBot/tests/test_pipeline.py:149` `[VERIFICADO]`).

### Dimensão 11 — Restrições de Uso, Termos de Serviço e Regras da Plataforma
- **Classificação:** **Nível III (Limitação Externa / Estrutural — Fronteira Legal e de Compliance Inegociável)**.
- **Evidência auditada:**
  - Os Termos de Serviço da Supercell proíbem automação não autorizada em contas/servidores produtivos, engenharia reversa do binário comercial, hooking e modificação de cliente.
  - Em `cr-memory-reader/README.md:13,77` `[DOCUMENTADO]`, vídeos demonstrando introspecção de memória sofreram remoção/limitação em plataformas, e `x86_64/内存读取技术指南.md:34` `[DOCUMENTADO]` confirma que o cliente oficial detecta e reinicia imediatamente ao anexar Frida.
  - Em `Hasty-CR/scripts/emulator.py:14-17,45-46` `[VERIFICADO]`, um default mal configurado de serial ADB chegou a apontar para a instância de outro jogo (*Clash of Clans*), ilustrando o risco operacional de automação sem trava estrita de ambiente/alvo.
- **Delimitação estrita e obrigatória do `AegisCR`:**
  1. **Zero evasão de anti-cheat ou acesso não autorizado:** o `AegisCR` **não implementa** leitura de memória (`/proc/<pid>/mem`), Frida, injeção de DLL/SO, decriptação de tráfego, spoofing de emulador/dispositivo ou modificação de APK.
  2. **Escopo autorizado de execução:** desenvolvimento, treinamento, avaliação e demonstração delimitados a **simuladores determinísticos offline** (`crforge`, `RoyaleSim`), **replays gravados** (shadow replay / avaliação offline) e **ambientes isolados e autorizados de teste/pesquisa acadêmica** (com verificação explícita de ambiente-alvo antes de qualquer atuação, bloqueando execução acidental em contextos não autorizados).
  3. **Governança de dados:** replays e datasets públicos (`IL_Replay`) sem coleta ou exposição de PII/tags privados (diferente de `Hasty-CR/data/ladder/battles_2p6.csv` `[VERIFICADO]`).

---

## 3. Matriz Consolidada de Riscos do `AegisCR`

| ID | Dimensão / Categoria | Severidade | Probabilidade | Classificação | Evidência de Referência (com tag) | Mitigação Concreta no `AegisCR` | Risco Residual |
|---|---|---|---|---|---|---|---|
| **R01** | Acesso a dados / Fog-of-war / Dependência de assets `crforge` | Alta | Alta | **Nível III** (mitig. II) | `cr-memory-reader/x86_64/My Own Findings.md:670-674` `[DOCUMENTADO]`; `crforge/build.gradle.kts:16-39` `[VERIFICADO]` | Proibir memory-reading; `BeliefTracker` 100% público; dual-adapter `CrForgeAdapter` + fallback `RoyaleSimAdapter` | Alto se assets `crforge` indisponíveis; moderado com fallback |
| **R02** | Balanceamento e novas cartas / evoluções / heróis | Alta | Alta | **Nível III** (mitig. II) | `ClashAI/pipeline/vocab.py:69-88` `[VERIFICADO]`; `ClashAI/loadable_decks.json` (183/1000) `[VERIFICADO]`; `CRBAB/yolo11_unit_detector.py` (7 não mapeadas) `[VERIFICADO]` | Política agnóstica a deck + `grown_rows` + `CardEmbedder` métrico + gerador sintético SAM + fail-closed `UNKNOWN_UNIT` | Moderado (exige janela de recarga pós-patch) |
| **R03** | Alterações de UI / HUD / idioma / perspectiva 3D | Média | Alta | **Nível II / III** | `CRBAB` diffs MuMu 720×1280 + PT-BR `[VERIFICADO]`; `ClashAI/actions.py:53-146` (erro 3–4 tiles afim) `[VERIFICADO]`; `RoyaleBot/runs/live_logs` (4/8 menu-stuck) `[VERIFICADO]` | `BoardWarp` ancorado; calibração dinâmica de HP em `t=0..3s`; OCR numérico independente de idioma; FSM de tela com histerese | Baixo a moderado (redesign radical exige re-calibração) |
| **R04** | Latência ponta-a-ponta (deploy ~1–1,5s + pipeline ~60ms + spikes) | Crítica | Alta | **Nível III** (deploy) / **Nível I** (local) | `crforge` `PLAY_DELAY_TICKS=20` `[VERIFICADO]`; `KataCR` `>240–500 ms` `[VERIFICADO]`; `RoyaleBot/crbab_*.jsonl` (`pol_ms max=3418ms`) `[VERIFICADO]` | Runtime ONNX único `≤ 65 ms` (sem PaddleOCR/JAX); `PendingActionLedger`; dead-reckoning cinemático; treino RL com `command_delay_ticks=20..26` | Moderado (atraso intrínseco de 1s do jogo é ineliminável) |
| **R05** | Ruído e erros de visão (oclusão VFX, confusão de lado/classe, falsos `Knight`) | Crítica | Alta | **Nível II** (VFX) / **Nível I** (bugs) | `ClashAI/obs_contract.py:547-557` (`R=0.855, P=0.886, wrong_spell=0.40`) `[VERIFICADO]`; `KataCR` (`R=0.797`) `[DOCUMENTADO]`; `RoyaleBot/decks.py:246-256` `[VERIFICADO]` | `YOLO11s-CR` com cabeça `belong` nativa; `ArenaByteTracker` + debouncing N-de-M; `UNKNOWN_UNIT` explícito; treino sob `VisionDegradationSim` | Moderado em lutas com alta densidade de VFX |
| **R06** | Incerteza de elixir e ciclo inicial do adversário + dupla contagem de spawns | Alta | Alta | **Nível III** (inicial) / **Nível II** (tracking) | `cr-memory-reader/x86_64/My Own Findings.md:635,670-674` `[DOCUMENTADO]`; `ClashAI/opp_elixir_count.py:21-29` `[VERIFICADO]`; `RoyaleGym/obs.py:2836-2850` (leak stealth) `[VERIFICADO]` | `BeliefTracker` com intervalo `[min,mode,max]`, re-base causal, filtro de spawns por `max_hp`/janela; zero vazamento de stealth no sim | Moderado (feitiços sem corpo/Collector/Mirror ainda geram deriva) |
| **R07** | Sim-to-real gap (física + ruído visual + distribuição de estados) | Crítica | Alta | **Nível II** | `RoyaleBot`: `56,0%` ghost vs `0W-15L` (`live.py`) e `2-67` (`crbab_*.jsonl`) `[VERIFICADO]`; `RoyaleSim` `~40,5%` divergência de resultado `[DOCUMENTADO]`; `Hasty-CR` bug 4 coroas `[VERIFICADO]` | `crforge` (100% tick-exact) como primário; `VisionDegradationSim` correlacionado no tempo; alinhar decodificador treino↔inferência; 4 estágios de validação | Moderado a alto até validação empírica em shadow/live |
| **R08** | Hardware local limitado (RX 580 DirectML sem CUDA, 15,89 GB RAM, 160 GB disco, risco `WHEA-18`) | Alta | Alta | **Nível III** (HW) / **Nível I** (ops) | Snapshot host `[VERIFICADO]`; `RoyaleBot/docs/ENGINEERING_LOG.md:134` (4× `WHEA-18`) `[DOCUMENTADO]`; `ClashAI/train_gen.py:139` (27 GB) `[VERIFICADO]` | Treino 100% em GPU CUDA na nuvem; inferência local leve ONNX DirectML/CPU com limite de threads e pacing térmico; datasets locais ≤ 25 GB | Baixo operacionalmente (depende de orçamento/disponibilidade cloud) |
| **R09** | Regressão/colapso em RL, overfitting a 1 deck/oponente, exploração de bugs do sim | Crítica | Média | **Nível II** | `RoyaleBot` `g1 56% -> g2 44,2%` `[VERIFICADO]`; `Hasty-CR` `gs_v3` `70% -> 31%`, `TILE_CONCENTRATION 32%` `[VERIFICADO]`; `ClashAI/rl_gate.py:135-147` `[VERIFICADO]` | BC → critic warmup → PPO com KL leash + liga PFSP multi-deck + âncora `[0]` + seleção minimax + `exploit_probe` + gates de promoção (`IC95 Wilson > 0`) | Baixo a moderado com governança estrita |
| **R10** | Acoplamento, drift de schema, nomes divergentes, paths hardcoded, mutação insegura de pesos | Alta | Média | **Nível I** | `RoyaleBot/play_via_crbab.py:241-258` (5 nomes quebrados) `[VERIFICADO]`; `start_royale_ai.ps1` (4 paths) `[VERIFICADO]`; `Hasty-CR/rl_policy.py:372-558` (overwrite após 1 jogo) `[VERIFICADO]` | `CanonicalCardID` com teste de bijeção em CI; schemas Pydantic/msgspec `extra="forbid"`; proibição absoluta de update de pesos ao vivo sem gate | Muito baixo (eliminável por engenharia e CI) |
| **R11** | Restrições de Termos de Serviço, regras de plataforma e risco de conta/ambiente | Crítica | Baixa–Média | **Nível III** | `cr-memory-reader/README.md:13,77` e `内存读取技术指南.md:34` `[DOCUMENTADO]`; `Hasty-CR/emulator.py:14-17` (serial Clash of Clans) `[VERIFICADO]` | Proibição total de memory-reading/Frida/bypass; escopo restrito a simulador offline, replays e ambientes autorizados; `TargetGuard` verificando ambiente antes de atuar | Residual legal zero em simulação/replays; fora de escopo em contas produtivas não autorizadas |

---

## 4. Dependências Críticas e Planos de Contingência

| Dependência Externa | Criticidade | Falha Esperada | Plano de Contingência Verificado |
|---|---|---|---|
| **Assets do cliente para `crforge` (`-Pcrforge.assetSource`) + JDK 21** | Crítica | Ausência ou versão desalinhada bloqueia `TableBuild` (`crforge/build.gradle.kts:16-39` `[VERIFICADO]`). | Ativar imediatamente `RoyaleSimAdapter` (`royalesim==0.1.55` já presente localmente `[VERIFICADO]`) com patch de fog-of-war (`STATUS_INVISIBLE`) para desbloquear Fases 1–7, migrando para `CrForgeAdapter` assim que os assets versionados estiverem disponíveis. |
| **GPU CUDA na Nuvem (Colab Pro / L4 / A10G / Cloud VM)** | Crítica | Sem CUDA local (`torch.cuda.is_available()==False` `[VERIFICADO]`), treino de YOLO11s, BC (4M+ rows) e PPO/Liga é inviável no host. | Pipeline de treino 100% empacotável via containers/scripts reproduzíveis (sem dependência de notebooks manuais frágeis) com export automático de checkpoints `.onnx` + `manifest.json` para o host local. |
| **Dataset público `VanguardX101/IL_Replay` (Hugging Face)** | Alta | Indisponibilidade ou alteração de schema dos 52 parquets (~825 MB, `ClashAI/tools/hf_manifest.json` `[VERIFICADO]`). | Verificação SHA-256 resumível + espelho local comprimido dos splits filtrados (~2–5 GB) + geração complementar via `crforge`/`ScriptedBot` e self-play. |
| **Driver DirectML / `onnxruntime-directml==1.24.4` na RX 580** | Alta | Atualização do `uv`/`pip` sobrescreve `onnxruntime-directml` por `onnxruntime` CPU-only (problema já observado em `start_royale_ai.ps1:22-23` `[VERIFICADO]`), ou carga excessiva dispara `WHEA-18`. | Pin exato no lockfile Windows + teste de fumaça de provider `DmlExecutionProvider` no startup + fallback automático para `CPUExecutionProvider` com redução de taxa de amostragem (`10 Hz`) e alerta de telemetria. |
| **Emulador Android / ADB / scrcpy em ambiente autorizado** | Média | Queda de stream H.264 (`E008` em `CRBAB/debug/bot.log` `[VERIFICADO]`), reinício de `screenrecord` a cada 179s ou erro de serial. | Priorizar captura de janela Win32 (`PrintWindow`, ~4 ms) como fonte primária no Windows com fallback `ScrcpyH264Source` (`exec-out`) + supervisor de reconexão automática + `TargetGuard` validando pacote/instância. |
