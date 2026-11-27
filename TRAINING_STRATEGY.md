# Estratégia de Treinamento e Simulação — Projeto `AegisCR` (Etapa 5)

> **Identidade:** `AegisCR` — Camada de Treinamento (`aegiscr.training`) e Simulação (`aegiscr.sim`).  
> **Fronteira de Execução e Hardware:** Treinamento massivo executado em **GPU CUDA na nuvem** (instâncias de computação com suporte acelerado a PyTorch/CUDA, ex.: A100/H100 ou L4/T4 em nuvem), com posterior exportação, quantização e validação em artefatos **ONNX** para inferência estritamente local no host de produção (Windows 10 Pro, Ryzen 5 5500X3D, AMD Radeon RX 580 8 GB DirectML sem CUDA `[VERIFICADO]`).  
> **Conformidade Ética e Técnica:** Treinamento conduzido exclusivamente em **simuladores determinísticos offline** e **datasets públicos/autorizados de replays**. Zero interceptação de tráfego, zero leitura de memória ao vivo e zero engenharia reversa de segurança.  
> **Convenção de Evidência:** `[VERIFICADO]` (comprovado em código, testes, logs ou artefatos auditados), `[DOCUMENTADO]` (presente apenas em documentação das referências), `[HIPÓTESE]` (inferência técnica/projeção de engenharia), `[DESCONHECIDO]` (sem dados suficientes).

---

## 1. Seleção, Calibração e Papel dos Simuladores

A experiência empírica das referências demonstrou que a escolha do simulador define a fronteira máxima de generalização do agente. Um simulador com divergências de regras ou física corrompe o sinal de aprendizado por reforço (RL).

### 1.1 Matriz de Decisão de Motores de Simulação

| Motor Candidato | Base Tecnológica | Conformidade com Regras do Jogo | Rendimento Aferido | Veredito Arquitetural no `AegisCR` | Justificativa com Base na Auditoria |
|---|---|---:|---:|---|---|
| **`crforge`** | Java 21 / Gradle 9.8.2 + JPype / C++ bridge | **`100,0%` tick-exact** (`20.763/20.763` batalhas reais validadas em `score-16.635.8.json`, `1.168/1.168` `diagnostic_match` local `[VERIFICADO]`) | ~`127k–504k` ticks/s (core) / ~`22k–64k` env steps/s em Python (318k ticks/s) `[DOCUMENTADO]` | **SIMULADOR PRIMÁRIO (`CrForgeAdapter`)** | Motor oficial de treino da política final e rollouts contrafactuais. Isolamento nativo de fog-of-war (`SeatView`/`require_fair()` `[VERIFICADO]`), suporte a rollouts ultra-rápidos (`fork_from` ~`103–216 µs` via `sun.misc.Unsafe` `[VERIFICADO]`) e schema v4/fields v1.1 completos. *Condição:* fornecimento legal de assets do cliente (`-Pcrforge.assetSource`) e JDK 21 `[VERIFICADO]`. |
| **`RoyaleGym` + `RoyaleSim`** | Python >=3.12 + Rust PyO3 wheel (`royalesim==0.1.55` local `[VERIFICADO]`) | **`~98,8%` pos / `~99,3%` HP** (67 replays privados, 76 cartas básicas + 1 herói `[DOCUMENTADO]`), porém **`~40,5%` de divergência no resultado final** em 200 ghosts `IL_Replay` `[DOCUMENTADO]` | ~`826–957` env steps/s (Python/JSON bridge) `[DOCUMENTADO]` | **SIMULADOR SECUNDÁRIO / BOOTSTRAP (`RoyaleSimAdapter`)** | Utilizado para prototipagem rápida local e bootstrap de pipelines. **Requer obrigatoriamente patch no `obs.py:2836-2850,4464-4510` para eliminar vazamento verificado de `STATUS_INVISIBLE`/`STATUS_HIDDEN` `[VERIFICADO]`**. Modelos pré-treinados nele passam por calibração obrigatória no `CrForgeAdapter` antes da promoção. |
| **`Hasty-CR/sim`** | Python puro (213 cartas implementadas) | **Inválida / Não Conforme**: bug crítico em `sim/match.py:799-802` que atribui até **4 coroas** por partida `[VERIFICADO]`; impasses de colisão em chargers (`test_body_block.py:124` `[VERIFICADO]`); zero medições de calibração real `[VERIFICADO]` | ~`400` ticks/s (~9 s/partida em 1 CPU) `[DOCUMENTADO]` | **REJEITADO ABSOLUTAMENTE** | A presença do bug de 4 coroas (comprovado nos relatórios `reports/eval_gs_v2_ppo_best.json:19` e `gs_v2_ppo_best_seed9000.json:63` registrando média de `3,05` coroas `[VERIFICADO]`) destrói a invariância de Bellman e corrompe o valor de vitória do RL. |

### 1.2 `VisionDegradationSim` (Ponte contra o Sim-to-Real Gap)
O colapso sim-to-real observado no `RoyaleBot` (score de `0.560` em 300 ghosts `IL_Replay` `[VERIFICADO]` caindo para `0W-15L` e `2/76` ao vivo `[VERIFICADO]`) ocorreu porque o modelo treinou sobre estados perfeitos, enquanto a visão real apresentava oclusões, quedas de detecção e atraso de atuação.

O `VisionDegradationSim` intercepta a saída do simulador (`CrForgeAdapter` ou `RoyaleSimAdapter`) antes de enviá-la ao `MatchState`, injetando ruído estatisticamente calibrado na matriz de confusão real do detector `YOLO11s-CR` e da captura:
- **Dropout de Detecção (Recall imperfeito):** `recall = 0.855` (baseado no benchmark de `ClashAI/obs_contract.py:547-615` `[VERIFICADO]` e consistente com os `0.796–0.797` de recall do `KataCR` `[DOCUMENTADO]`). Tropas têm `14,5%` de chance de não serem reportadas em um frame isolado;
- **Falsos Positivos e Confusão de Classe:** `precision = 0.886`; ruído gaussiano espacial no centróide `σ_pos = 0.45` tiles;
- **Confusão de Time (*Team Flip*):** tropas com `15%` de probabilidade de serem rotuladas como `UNKNOWN_TEAM` e `5%` de inversão estocástica temporária corrigida no tracker;
- **Persistência Temporal de Ruído:** ao contrário de `RoyaleBot/obs_noise.py` (que aplicava ruído i.i.d. independente a cada tick, irreal para vídeo `[VERIFICADO]`), o `VisionDegradationSim` usa ruído autoregressivo de 1ª ordem (`AR(1)`, correlação temporal `ρ = 0.75`), modelando oclusões que duram de `0,3 s` a `1,5 s`;
- **Atraso de Pipeline e Deploy:** injeção estocástica de latência de observação de `80–250 ms` e latência de comando de `1,0–1,3 s` (`command_delay_ticks = 20..26` a 20 Hz), corrigindo a omissão verificada no treino do `RoyaleBot` onde `train.py` não passava `command_delay_ticks` ao `make_env` `[VERIFICADO]`;
- **Quantização e Incerteza de HUD:** arredondamento de elixir próprio para inteiros com jitter `±0.3` e mascaramento total do elixir do adversário (forçando aprendizado via `BeliefTracker`).

---

## 2. Pipeline de Treinamento Progressivo em 4 Estágios

O aprendizado é estruturado em estágios cumulativos. Nenhum estágio avança sem atingir critérios quantitativos estritos (Go/No-Go Gates).

```mermaid
flowchart TD
    subgraph EST0["Estagio 0: Treinamento e Calibracao da Percepcao Visual (GPU CUDA)"]
        SYNTH["Gerador Sintetico em Camadas (Estilo SAM / KataCR)"]
        MUMU["Dataset Real Rotulado (MuMu Frames + Hard-Mined)"]
        YOLO_TR["Treino YOLO11s-CR + SideCls-32 (640x640, Augmentations)"]
        HUD_TR["Treino CardEmbedder Metrico + CNNs Elixir/Timer/TowerHP"]
        GATE0{"Portao 0: mAP@50 >= 0.85 & Latencia RX580 <= 35ms?"}
    end

    subgraph EST1["Estagio 1: Pre-treino Supervisionado / Behavioral Cloning (GPU CUDA)"]
        REPLAYS["Dataset Replays Pro (IL_Replay 252k + VanguardX101)"]
        VDEG_BC["VisionDegradationSim Ativo (Ruido Calibrado AR-1)"]
        TRANS_BC["Treino EntityAttentionPolicy (Perda Fatorada, Espelhamento L/R)"]
        GATE1{"Portao 1: Validation NLL <= 0.60 & Top-3 Action Acc >= 72%?"}
    end

    subgraph EST2["Estagio 2: Refinamento por Reinforcement Learning (PPO + Liga PFSP)"]
        WARM["Critic Burn-In / Value Head Warmup (1M steps, ator congelado)"]
        PPO["PPO Clipped + Leash KL Adaptativo a Politica BC"]
        PBRS["Potential-Based Reward Shaping (Gamma Alinhado 0.999)"]
        CF_CR["Counterfactual Credit Assignment (CRN via crforge fork_from)"]
        LEAGUE["Liga Auto-Play PFSP (Oponentes Diversificados + Estilos)"]
        RHYTHM["Rhythm Locks (Trava de Ritmo de Elixir e Frequencia)"]
        GATE2{"Portao 2: Winrate >= 60% vs BC & Zero Regressao em Ghosts?"}
    end

    subgraph EST3["Estagio 3: Curriculo de Cenarios Criticos e Probes Adversariais"]
        DRILLS["Curriculo Tatico (Defesa Extrema, Kite, Contra-Ataque, Overtime)"]
        PROBES["Adversarial Exploit Probes (Tile Concentration, Anti-Stall)"]
        GATE3{"Portao 3: Aprovacao Integral nos 10 Dominios & Probes OK?"}
        EXPORT["Exportacao ONNX + Quantizacao INT8/FP32 + Registro Imutavel"]
    end

    SYNTH --> YOLO_TR
    MUMU --> YOLO_TR
    YOLO_TR --> GATE0
    HUD_TR --> GATE0
    GATE0 -- "Sim" --> TRANS_BC

    REPLAYS --> VDEG_BC
    VDEG_BC --> TRANS_BC
    TRANS_BC --> GATE1
    GATE1 -- "Sim" --> WARM

    WARM --> PPO
    PPO <--> PBRS
    PPO <--> CF_CR
    PPO <--> LEAGUE
    PPO <--> RHYTHM
    LEAGUE --> GATE2
    GATE2 -- "Sim" --> DRILLS

    DRILLS --> PROBES
    PROBES --> GATE3
    GATE3 -- "Sim" --> EXPORT
```

---

### 2.1 Estágio 0 — Percepção Visual (Modelos de Visão e HUD)

- **Arquitetura e Componentes:**
  - `YOLO11s-CR`: modelo âncora `640×640` com 233 classes canônicas do vocabulário (tropas, construções, feitiços em voo, áreas de feitiço e formas evolução/herói), treinado com *padding_belong* ou classificador dedicado de lado `SideCls-32` (`1,15 MB`, arquitetura verificada no `RoyaleBot` `[VERIFICADO]`).
  - `CardEmbedder`: rede métrica de 128 dimensões com perda contrastiva/triplet loss para reconhecimento agnóstico de cartas em slots de mão, operando em `<= 5 ms` em CPU ONNX.
  - `TowerHPReader` + `ElixirReader` + `TimerPhaseReader`: leitores compactos em CNN com OCR numérico CTC para relógio/fase e calibração dinâmica nos primeiros 3 segundos da partida (HP inicial de torres princesa/rei para determinar o nível da partida entre 1 e 15, eliminando as constantes fixas `3052/4824` do `CRBAB` `[VERIFICADO]`).
- **Dados de Treinamento:**
  - Gerador sintético em 4 camadas derivado do pipeline SAM (`Segment Anything`) documentado no `KataCR` (`build_dataset/generator.py` `[VERIFICADO]`), simulando sobreposição, variações de arena, sombras e filtros de cor/buffs (congelado, fúria, invisibilidade);
  - Dataset real de quadros difíceis minerados de emuladores (MuMu Player) com compressão H.264, oclusões de feitiço e animações de deploy (expandindo o dataset de 2.000 imagens verificado em `RoyaleBot/runs/mumu_dataset` `[VERIFICADO]`);
  - Aumentações: espelhamento horizontal, variação de brilho/contraste, inserção estocástica de banners/mensagens de emote e artefatos de compressão de vídeo.
- **Funções de Perda e Otimizador:**
  - `YOLO11s-CR`: $\mathcal{L}_{\text{YOLO}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}$.
  - `SideCls-32`: Entropia Cruzada Binária para pertença (`ally` vs `enemy`).
  - Otimizador: SGD com momentum (`0.937`), *weight decay* `0.0005`, *warmup* de 3 épocas, taxa de aprendizado inicial `1e-2` com decaimento por cosseno.
- **Critério de Parada / Portão de Aprovação (Portão 0):**
  - $mAP_{50} \ge 0.850$ no conjunto de validação real mantido à parte (harmonizado com os índices do `KataCR` `v0.7.11` $AP_{50}=0.846$ e `v0.7.12` $AP_{50}=0.843$ `[DOCUMENTADO]`);
  - Latência de inferência no hardware de destino (RX 580 DirectML) $\le 35\text{ ms}$;
  - Taxa de falso positivo em telas de carregamento/menu $\le 0.001$.

---

### 2.2 Estágio 1 — Pré-treino Supervisionado / Behavioral Cloning (BC)

- **Objetivo:** Estabelecer uma política basal competente e estável que replique a distribuição de jogadas de especialistas humanos, eliminando a fase de exploração aleatória caótica no RL.
- **Dataset:** Shards processados a partir dos 252k replays públicos do Hugging Face (`VanguardX101/IL_Replay` `[VERIFICADO]`), re-executados pelo `ReplayLabeller` do `crforge` (`audit_sims.md` `[VERIFICADO]`) para extrair tuplas `(MatchState, Action)` alinhadas à grade canônica `18 × 32`. Amostragem balanceada entre arquétipos (para não super-representar decks de ciclo como Hog 2.6 ou X-Bow, conforme advertido em `ClashAI/pipeline/train_gen.py:76-160` `[VERIFICADO]`).
- **Simulação com Ruído (`VisionDegradationSim`):** Todo o treinamento supervisionado ocorre aplicando ruído estocástico temporalmente correlacionado (`AR(1)`) nas entradas do `MatchState`, forçando o modelo a aprender invariância a pequenas oscilações de posição e detecções perdidas.
- **Função de Perda Fatorada:**
  $$\mathcal{L}_{\text{BC}} = \mathcal{L}_{\text{act\_gate}} + \lambda_{\text{card}} \mathcal{L}_{\text{card}} + \lambda_{\text{spatial}} \mathcal{L}_{\text{spatial}} + \lambda_{\text{aux}} \mathcal{L}_{\text{aux}}$$
  - $\mathcal{L}_{\text{act\_gate}}$: Entropia Cruzada Binária sobre a decisão de jogar no passo corrente vs aguardar (`WAIT`);
  - $\mathcal{L}_{\text{card}}$: Entropia Cruzada sobre o slot da mão (0 a 3), mascarada apenas por cartas disponíveis e com elixir suficiente (`afford_mask`);
  - $\mathcal{L}_{\text{spatial}}$: Entropia Cruzada sobre a grade espacial `18 × 32` (`576` classes ou cabeça bidimensional fatorada `18 + 32`), mascarada por `LegalPlacementMask`;
  - $\mathcal{L}_{\text{aux}}$: Entropia Cruzada da cabeça de valor (distribuição de diferença final de coroas $-3 \dots +3$, com 7 classes) e erro médio quadrático da estimativa de elixir do oponente.
- **Hiperparâmetros:**
  - Otimizador: AdamW ($\beta_1=0.9, \beta_2=0.98$, *weight decay* $0.01$);
  - *Learning rate*: *OneCycleLR* com pico em $3 \times 10^{-4}$, *warmup* de 5% dos passos;
  - Tamanho de lote: 256;
  - Regularização: *Dropout* $0.1$, *gradient clipping* na norma $1.0$, data augmentation via espelhamento horizontal ($p=0.5$).
- **Critério de Parada / Portão de Aprovação (Portão 1):**
  - $\text{Validation NLL} \le 0.60$ (superando a marca histórica do `human_clone_hog26_v3` no `RoyaleBot`: $\text{best\_val\_nll} = 0.6117$ `[VERIFICADO]`);
  - Acurácia Top-3 de ação combinada (carta + quadrante) $\ge 72\%$;
  - Disciplina de elixir: zero jogadas geradas com custo superior ao elixir disponível.

---

### 2.3 Estágio 2 — Refinamento por RL (PPO + Liga PFSP + Atribuição Contrafactual)

- **Objetivo:** Superar os limites do comportamento puramente imitativo, otimizando a política para tomada de decisões estratégicas de longo prazo, maximização de taxa de vitórias e resistência a explorações adversariais.
- **Fase 2.1 — Aquecimento do Crítico (*Value Head Warmup*):**
  - Congela os pesos do extrator de características e da cabeça de política do ator durante os primeiros $1.000.000$ passos de ambiente no simulador;
  - Otimiza exclusivamente a cabeça do crítico com TD-learning/GAE, garantindo que o estimador de valor $V_\phi(s)$ convirja antes que seus gradientes desestabilizem a política treinada no Estágio 1 (evitando a divergência de valor negativa observada nos relatórios iniciais de PPO do `RoyaleBot` `[VERIFICADO]`).
- **Fase 2.2 — Algoritmo PPO com Âncora KL Adaptativa (*KL Leash*):**
  - Função objetivo com penalização KL em relação ao modelo basal clonado do Estágio 1 ($\pi_{\text{BC}}$):
    $$\mathcal{L}_{\text{PPO}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) - \beta_t \mathbb{D}_{\text{KL}}(\pi_{\text{BC}}(\cdot|s_t) \parallel \pi_\theta(\cdot|s_t)) \right]$$
  - Razão de probabilidade fatorada: $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$; $\epsilon = 0.15$;
  - Coeficiente de penalidade adaptativo $\beta_t$: ajustado dinamicamente para manter a divergência KL média em torno do alvo $\text{kl\_target} = 0.10$ ($\beta \in [0.03, 3.0]$, lógica comprovada em `ClashAI/pipeline/rl_royale.yaml:113-118` `[VERIFICADO]`), impedindo que a política sofra colapso de política (*policy collapse*) e adote estratégias degeneradas de spam.
- **Fase 2.3 — *Potential-Based Reward Shaping* (PBRS) com $\gamma$ Alinhado:**
  - Aplicação rigorosa do teorema de Ng et al. (1999) para garantir preservação da política ótima:
    $$F(s, a, s') = \gamma \Phi(s') - \Phi(s)$$
  - **Correção mandatória do erro do `RoyaleBot`:** O `RoyaleBot` utilizava $\gamma = 0.995$ na função de shaping enquanto o PPO operava com $\gamma = 0.997 \dots 0.999$, violando matematicamente a invariância de potenciais e introduzindo viés artificial no valor dos estados `[VERIFICADO]`. No `AegisCR`, o fator de desconto $\gamma = 0.999$ por step (ou $0.99994^{\Delta t}$ por tick de 50 ms) é **rigorosamente idêntico** no cálculo de $F(s, a, s')$, no cálculo das vantagens GAE ($\lambda = 0.95$) e no alvo de Bellman.
  - Função de Potencial Composta $\Phi(s)$:
    $$\Phi(s) = w_{\text{crown}} \cdot \Delta\text{Crowns}(s) + w_{\text{hp}} \cdot \Delta\text{TowerHP}(s) + w_{\text{trade}} \cdot \text{SolvencyTrade}(s)$$
    - $\Delta\text{Crowns}(s) = \text{Crowns}_{\text{ally}} - \text{Crowns}_{\text{enemy}}$ (limitado em $[-3, +3]$, imune a bugs de 4 coroas);
    - $\Delta\text{TowerHP}(s) = \sum \text{HP}_{\text{frac}}(\text{Torres Aliadas}) - \sum \text{HP}_{\text{frac}}(\text{Torres Inimigas})$;
    - $\text{SolvencyTrade}(s)$: potencial de solvência que penaliza déficit defensivo em rota com ameaça ativa (baseado em `ClashAI/pipeline/reward_shaping.py` `[VERIFICADO]`).
- **Fase 2.4 — Atribuição de Crédito Contrafactual com Common Random Numbers (CRN):**
  - Implementado sobre o `CrForgeAdapter` aproveitando o recurso de bifurcação de estado em memória `fork_from` (~`103–216 µs` `[VERIFICADO]`):
  - Em momentos de inflexão tática identificados pelo `TacticalAnalyzer` (ex.: deploy de win-condition, feitiço pesado contra agrupamento, defesa contra push mortal), o ambiente realiza $K=4$ bifurcações paralelas avaliadas sob as mesmas sementes aleatórias (CRN), calculando a vantagem contrafactual:
    $$\hat{A}_{\text{CF}}(s, a) = Q(s, a) - \frac{1}{K}\sum_{j=1}^K Q(s, a_j)$$
  - Essa técnica reduz drasticamente a variância do retorno em jogos de estratégia, isolando o mérito real da decisão tática do ruído de ações subsequentes do oponente (comprovado no módulo `cf_credit.py` do `ClashAI` `[VERIFICADO]`).
- **Fase 2.5 — Liga de Treinamento Auto-Play com PFSP (*Prioritized Fictitious Self-Play*):**
  - População de oponentes composta por:
    - Snapshots congelados históricos do próprio `AegisCR` (gerações anteriores);
    - Agente âncora do Estágio 1 (modelo BC original);
    - Bots com heurísticas especializadas e perfis táticos diversificados (agressivo, passivo/controle, siege, beatdown);
  - Amostragem de oponentes ponderada pela taxa de insucesso recente (*PFSP Hard*, $P(\text{oponente}) \propto (1 - \text{WinRate})^{\gamma_{\text{pfsp}}} + \epsilon_{\text{floor}}$), forçando o agente a enfrentar os estilos que mais exploram suas fraquezas correntes;
  - Randomização de estilo e deck do oponente a cada episódio (mudança de cadência de feitiço, viés de rota esquerda/direita, agressividade na ponte).
- **Fase 2.6 — Travas Comportamentais de Ritmo (*Rhythm Locks*):**
  - O loop de treinamento audita métricas comportamentais a cada $2.000.000$ de passos de ambiente. O treinamento é pausado com acionamento de alerta se:
    - O elixir médio no instante do deploy cair mais de $1.0$ unidade em relação à média do clone humano (prevenindo o problema documentado em `RoyaleBot`, onde $52\%$ das jogadas ocorreram com $\le 3$ de elixir `[VERIFICADO]`);
    - A frequência de ativação de feitiços sem tropas inimigas no raio de efeito exceder $2\%$;
    - A dispersão espacial de colocação colapsar para uma única coordenada (evitando exploits de posicionamento repetitivo).
- **Critério de Parada / Portão de Aprovação (Portão 2):**
  - Taxa de vitória $\ge 60\%$ contra o modelo de Behavioral Cloning do Estágio 1 em bateria pareada de 500 partidas com rotação de assento (lado azul e vermelho);
  - Validação estrita em partidas `ghost` sem regressão estatisticamente significativa ($p < 0.05$ via teste de bootstrap pareado, corrigindo a divergência de métrica identificada em `RoyaleBot/docs/GHOST_BASELINE.md` `[VERIFICADO]`);
  - Taxa de jogadas ilegais ou rejeitadas pelo motor $= 0.0\%$.

---

### 2.4 Estágio 3 — Currículo de Cenários Especializados e Testes Adversariais

- **Objetivo:** Refinar o desempenho em situações extremas e raras de jogo que aparecem com baixa frequência em partidas completas, mas decidem campeonatos e partidas ranqueadas.
- **Currículo de Cenários Táticos Sintéticos (`TacticalDrillEnv`):**
  - O ambiente reinicializa partidas diretamente em estados críticos específicos gravados em snapshots determinísticos:
    1. *Defesa Extrema sob Desvantagem de Elixir:* push inimigo de 14 de elixir cruzando a ponte com apenas 5 de elixir disponível na mão própria;
    2. *Geometria de Kite e Distração de Tanques:* condução de P.E.K.K.A/Mega Knight para o centro da arena ou rota oposta utilizando tropas leves;
    3. *Ativação de Torre do Rei:* cenários com Tornado ou distração milimétrica ativando a Torre do Rei contra Goblin Barrel, Miner ou Hog Rider;
    4. *Final de Partida / Morte Súbita (Tiebreaker):* 30 segundos restantes com ambas as torres princesas abaixo de 800 HP, exigindo equilíbrio milimétrico entre defesa hermética e ciclo letal de feitiços;
    5. *Conversão de Contra-Ataque:* defesa bem-sucedida com suporte vivo, testando a decisão do `CounterAttackModule` entre transicionar para ataque com tanque na ponte vs acumular elixir.
- **Sondas Adversariais de Exploração (*Adversarial Exploit Probes*):**
  - Aplicação do algoritmo `exploit_probe.py` (verificado no `Hasty-CR` `[VERIFICADO]`):
    - *Probe de Concentração de Tiles:* detecta se o agente adquiriu vício cego de posicionamento em coordenadas específicas da arena (ex.: sempre jogar torre defensiva na mesma coordenada mesmo sob feitiço inimigo contínuo);
    - *Probe de Anti-Stall:* testa se o agente trava em inação prolongada quando o oponente não joga nada até 10 de elixir;
    - *Probe de Vulnerabilidade a Feitiços:* avalia se o agente posiciona tropas de suporte coladas à torre sob risco iminente de feitiço pesado (Fireball/Rocket/Lightning).
- **Critério de Parada / Portão de Aprovação (Portão 3):**
  - Taxa de sucesso $\ge 80\%$ na suíte de cenários táticos críticos;
  - Zero vulnerabilidades críticas identificadas pelas sondas adversariais;
  - Paridade visual confirmada: modelo mantém taxa de vitórias $\ge 55\%$ quando submetido ao `VisionDegradationSim` com ruído máximo;
  - **Exportação do Pacote Final de Inferência:** conversão do modelo aprovado para formato ONNX, quantização em precisão mista FP32/INT8 para CPU, geração de metadados imutáveis (`model_hash`, `commit_sha`, `vocabulary_sha256`) e arquivamento no `ModelRegistry` sob a tag `challenger`.

---

## 3. Cobertura dos 10 Domínios Obrigatórios de Treinamento

A tabela a seguir consolida a metodologia pedagógica, arquiteturas e métricas de validação aplicadas em cada um dos 10 domínios do problema:

| # | Domínio de Treinamento | Módulo Responsável | Metodologia de Aprendizado e Estágio | Mecanismo de Treinamento e Perda | Métrica Quantitativa de Validação |
|---|---|---|---|---|---|
| 1 | **Reconhecimento Visual** | `aegiscr.vision` | Aprendizado Supervisionado em GPU (Estágio 0) | Detecção de objetos YOLO11s com *padding_belong* + loss CIoU/BCE/DFL em imagens sintéticas SAM + MuMu real | $mAP_{50} \ge 0.850$, latência DirectML $\le 35\text{ ms}$ na RX 580 `[VERIFICADO]` |
| 2 | **Interpretação do Estado** | `aegiscr.state` (`MatchState`) | Engenharia de Features + Tokenização de Entidades | Filtro Kalman (`ArenaByteTracker`) para velocidade + codificação Fourier 2D espacial + vetor tático determinístico | Erro de tracking de ID $\le 2\%$, consistência cinemática espacial |
| 3 | **Estimativa de Recursos** | `aegiscr.state` (`BeliefTracker`) | Aritmética Exata + Rastreamento Probabilístico | Deduplicação de enxames (`SpawnDeduplicator`) + integração de taxas de regeneração por fase + cabeça auxiliar supervisionada $\mathcal{L}_{\text{aux\_elixir}}$ | Desvio absoluto médio na estimativa de elixir do oponente $\le 1.2$ gotas |
| 4 | **Seleção de Cartas** | `aegiscr.decision` (`EntityAttentionPolicy`) | Imitation Learning (Estágio 1) refinado por PPO (Estágio 2) | Ponteiro dot-product equivariante sobre a mão + máscara estrita de acessibilidade (`ready_mask ∧ cost <= elixir`) | Acurácia Top-1 de seleção de carta $\ge 82\%$ em validação supervisionada |
| 5 | **Posicionamento Espacial (*Placement*)** | `aegiscr.decision` (`EntityAttentionPolicy`) | BC Supervisionado + Refinamento Espacial RL | Cabeça espacial fatorada ($18 \times 32$) condicionada no embedding da carta + `LegalPlacementMask` estrita | Zero posicionamento em célula ilegal; erro médio de distância ao ponto ótimo $\le 0.8$ tiles |
| 6 | **Estratégias Ofensivas** | `aegiscr.decision` (`OffenseModule`) | RL Self-Play (Estágio 2) + Cenários Táticos (Estágio 3) | Recompensa por dano em torre adversária + bônus de pressão de rota dupla contra decks pesados + *anti-spell-value* | Dano líquido positivo em torres por ciclo de ataque; zero push desprovido de suporte |
| 7 | **Estratégias Defensivas** | `aegiscr.decision` (`DefenseModule`) | PPO com PBRS (Estágio 2) + Drills de Defesa (Estágio 3) | Recompensa de solvência defensiva (`solvency`) + bônus de kite/pull central + penalidade severa por dano sofrido em torre | Taxa de mitigação de dano $\ge 85\%$ em pushes ofensivos de mesmo custo de elixir |
| 8 | **Contra-Ataques** | `aegiscr.decision` (`CounterAttackModule`) | Avaliação Explícita Pós-Defesa + RL (Estágios 2 e 3) | Crédito contrafactual (CRN via `fork_from`) isolando o ganho de converter tropas sobreviventes vs acumular elixir | Eficiência de conversão: valor de dano causado por tropas sobreviventes $\ge 1.5\times$ o investimento adicional |
| 9 | **Adaptação ao Oponente** | `aegiscr.adaptation` (`OpponentProfiler`) | Modelagem Bayesiana Online + Aprendizado Não-Estacionário | Rastreamento do ciclo de 8 cartas + inferência de arquétipo/counters + decaimento exponencial adaptativo ($\lambda_{\text{half}} = 25..45\text{ s}$) | Identificação de arquétipo em $\le 4$ cartas reveladas; adaptação a mudança de rota em $\le 20\text{ s}$ |
| 10 | **Decisão em Situação Crítica** | `aegiscr.decision` (`StrategicMode` / `SafetyShield`) | Treinamento Curricular Especializado (Estágio 3) | Drills de morte súbita, defesa desesperada com 1 torre a menos e finalização de partida por feitiços rápidos | Taxa de conversão de vitória em Overtime $\ge 65\%$ quando à frente em dano acumulado |

---

## 4. Pipeline de Dados, Armazenamento e Prevenção de Falhas

### 4.1 Infraestrutura de Dados e Versionamento
- **Coleta e Ingestão de Replays:**
  - Extração a partir do dataset público Hugging Face `VanguardX101/IL_Replay` em formato Parquet particionado;
  - Filtragem por integridade de regras e nível competitivo (replays com jogadores do Top-10.000 global ou grandes desafios);
  - Conversão determinística para arquivos compactados de tensores NumPy memmap (`.npz` ou `.npy`) contendo tokens de estado e ações;
- **Esquema de Particionamento e Validação Anti-Contaminação:**
  - **Divisão determinística estrita por Hash de Partida:** a atribuição das partidas aos conjuntos `train` ($80\%$), `val` ($10\%$) e `heldout_test` ($10\%$) é calculada via $\text{CRC32}(\text{match\_id}) \pmod{100}$. Isso garante que estados ou desdobramentos de uma mesma partida jamais existam simultaneamente nos conjuntos de treino e avaliação (eliminando o risco de contaminação cruzada temporal ou de jogadores);
  - **Versionamento Criptográfico:** todo lote de dados recebe uma digest SHA-256 única associada ao catálogo canônico de cartas `card_catalog.json`. Qualquer alteração em atributos de cartas invalida os caches pré-compilados.

### 4.2 Defesas Concretas contra Modos de Falha de Treinamento

```mermaid
flowchart LR
    F1["1. Overfitting / Memorizacao"] --> D1["Espelhamento L/R, Ruido AR-1, Dropouts, Regularizacao L2"]
    F2["2. Estrategias Quebradicas / Rigidas"] --> D2["Liga Auto-Play PFSP, Randomizacao de Estilos e Decks"]
    F3["3. Regressao de Desempenho"] --> D3["Travas de Ritmo, Ancora KL Adaptativa ao Modelo BC"]
    F4["4. Recompensas Mal-Especificadas"] --> D4["PBRS de Ng et al. com Gamma Rigorosamente Alinhado (0.999)"]
    F5["5. Dependencia de Cenario Unico"] --> D5["Curriculo Abrangente em 10 Dominios + Sondas Adversariais"]
    F6["6. Contaminacao Treino/Teste"] --> D6["Particionamento Determinismo por CRC32(match_id)"]
```

1. **Defesa contra Overfitting / Memorização:**
   - Aumento de dados por espelhamento horizontal simétrico de arena ($p = 0.5$);
   - Injeção contínua do `VisionDegradationSim` durante as etapas supervisionada e por reforço;
   - Regularização de entropia da política e *weight decay* nos parâmetros do Transformer.
2. **Defesa contra Estratégias Quebradiças (*Brittle Strategies*):**
   - Treinamento contra liga diversificada de oponentes (PFSP) impedindo a especialização em um único estilo de jogo;
   - Perturbação estocástica das decisões de tempo de espera ($\Delta t \pm 50\text{ ms}$).
3. **Defesa contra Regressão de Desempenho (*Performance Catastrophe*):**
   - Aplicação da âncora de divergência KL em relação ao modelo basal supervisionado ($\beta \cdot \mathbb{D}_{\text{KL}}$);
   - *Rhythm Locks* que monitoram o consumo e ritmo de elixir a cada 2M passos, abortando a iteração caso o agente comece a queimar elixir prematuramente.
4. **Defesa contra Recompensas Mal-Especificadas (*Reward Hacking*):**
   - Utilização exclusiva de *Potential-Based Reward Shaping* matematicamente neutro, garantindo que a política que maximiza o retorno com shaping seja idêntica à que maximiza a taxa real de vitórias;
   - Eliminação total de recompensas esparsas baseadas em contagem incorreta de coroas (garantia de conformidade estrita de 1 a 3 coroas).
5. **Defesa contra Superdependência de Cenário Único:**
   - Validação contínua através das suítes de cenários sintéticos e sondas adversariais do Estágio 3.
6. **Defesa contra Contaminação de Avaliação (*Data Leakage*):**
   - Separação completa de splits por hash de partida, mantendo 200 partidas no pool `ghosts_heldout` intocadas por qualquer etapa de otimização de pesos.

---

## 5. Plano de Alocação de Computação: Nuvem (CUDA) vs Host Local

A tabela a seguir define as fronteiras operacionais de infraestrutura para viabilizar o projeto sob o orçamento de hardware do ambiente de desenvolvimento:

| Componente de Trabalho | Plataforma Alocada | Especificação de Recursos | Framework / Runtimes | Justificativa Operacional |
|---|---|---|---|---|
| **Treinamento YOLO11s-CR (Estágio 0)** | **Nuvem (Cloud GPU)** | Instância com GPU NVIDIA (ex.: A100 / L4 / T4, 16–24 GB VRAM) | PyTorch 2.x + CUDA 12.x + Ultralytics | O host local (RX 580 DirectML) não suporta CUDA e demoraria centenas de horas; o treinamento de visão requer alto paralelismo de convoluções. |
| **Treinamento BC e PPO (Estágios 1, 2 e 3)** | **Nuvem (Cloud GPU / CPU Cluster)** | Multi-core CPU (16–32 vCPUs para instâncias paralelas de `crforge`) + 1 GPU CUDA | Java 21 JDK + JPype + PyTorch CUDA | `crforge` atinge mais de 300k ticks/s em instâncias com múltiplos núcleos; a otimização de gradientes de 4M de parâmetros do Transformer roda em batches acelerados por GPU. |
| **Geração de Artefatos de Produção** | **Nuvem → Host** | Pipeline de build CI/CD | ONNX, ONNX Runtime Tools, Netron | Conversão dos checkpoints PyTorch (`.pt` / `.safetensors`) para modelos `.onnx` otimizados com quantização dinâmica INT8/FP32 e validação de saída. |
| **Validação e Testes Unitários de Simulação** | **Host Local** | Windows 10 Pro, Ryzen 5 5500X3D (6c/12t), 15,89 GB RAM | Python 3.12 + PyTest + Rust (`royalesim`) / JDK 21 | Execução local rápida de testes de regressão, suites unitárias do `aegiscr` e conferência de schemas sem custo de nuvem. |
| **Inferência e Decisão ao Vivo** | **Host Local** | Ryzen 5 5500X3D + AMD Radeon RX 580 8 GB VRAM | `onnxruntime-directml==1.24.4` (GPU) + ONNX Runtime CPU | Execução da visão (YOLO11s-CR) na GPU via DirectML (~32 ms) e decisão neural no processador Ryzen (~7 ms), respeitando o teto de 60 ms por ciclo. |
| **Armazenamento de Telemetria e Logs** | **Host Local** | Disco local (~160 GB livres: `C:` 116 GB + `D:` 44 GB `[VERIFICADO]`) | Parquet (dados tabulares de partida) + SQLite (metadados) | Gravação assíncrona com rotação periódica e cota máxima configurada em 25 GB, evitando esgotamento de disco. |
