<div align="center">

# 🛡️ AegisCR

**Percepção visual para um agente autônomo de Clash Royale — só pixels, captura passiva, nenhum acesso à memória do jogo.**

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-DirectML-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?logo=opencv&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-MuMu_Player_12-0078D6?logo=windows&logoColor=white)

[Documentação](docs/README.md) · [Relatório de remediação](docs/remediation/PHASE_3_REMEDIATION_REPORT.md) · [Validação ao vivo](docs/validation/LIVE_VISION_VALIDATION_REPORT.md)

<img src="docs/assets/inspector_live_x2.jpg" alt="Inspetor de diagnóstico do AegisCR em uma partida ao vivo no MuMu: frame bruto, visão anotada e mapa tático 18x32 com HUD" width="900"/>

<sub>Inspetor de diagnóstico em uma partida ao vivo (MuMu, 720×1280, 0:54 com elixir x2): frame bruto · detecções anotadas · mapa tático 18×32 com o estado lido do HUD.</sub>

</div>

---

O AegisCR transforma o vídeo de uma partida de Clash Royale em um **`MatchState` tipado**: unidades em coordenadas de tile, HP das torres, mão de cartas, elixir, relógio, fase da partida, crença sobre o elixir e o deck do oponente e o ciclo de vida das ações enviadas. Tudo vem da tela — captura H.264 passiva do emulador via ADB, YOLO11s em ONNX/DirectML e leitores de HUD em OpenCV. É a camada de percepção sobre a qual a estratégia (Fase 4) será construída, e ela só avança com evidência medida.

## ✨ O que já funciona

- **Captura passiva ao vivo** — stream H.264 do MuMu (`127.0.0.1:16384`) pelo ADB do próprio emulador, ~34 FPS; nenhum toque é enviado.
- **Arena canônica** — todo frame (576×1280, 720×1280, 1080×1920) é projetado numa arena 576×896 única; tiles com erro de ~0,19 tile nas torres.
- **Detecção de 267 classes** — YOLO11s via ONNX Runtime DirectML, roteada para 124 cartas com custo, tipo e HP vindos de um catálogo gerado.
- **Torres** — HP pela fronteira preenchimento/trilho da barra, rei destruído pela coroa, nível configurável.
- **Mão de cartas** — reconhecimento sem duplicatas, carta cinza/indisponível, slot vazio, próxima carta, estabilização temporal.
- **HUD** — elixir com validade, relógio `M:SS` por OCR de dígitos, fase x2 pelo selo, `ScreenState` que falha fechado.
- **Rastreamento** — atribuição ótima (Kuhn-Munkres), histerese de carta/time, expiração por tempo, velocidade fisicamente limitada.
- **Estado do jogo** — crença de elixir do oponente cobrada uma vez por unidade, ledger de ações que só confirma unidades novas.
- **Inspetor de diagnóstico** — painel triplo (bruto · anotado · mapa + telemetria) para gravações ou ao vivo.

## 📊 Resultados medidos

Números da remediação da Fase 3 (P0/P1). Ground truth lido à mão nos frames; detalhes e limites em [`docs/remediation`](docs/remediation/PHASE_3_REMEDIATION_REPORT.md).

| Subsistema | Antes | Depois |
|---|---|---|
| Projeção na grade (landmarks de torre) | erro de 3,9–12 tiles | **RMSE 0,19 tile** em 576×1280, 720×1280 e 1080×1920 |
| Torres/barras vazando como entidades | 70 % das entidades | **0** em 721 frames |
| HP das torres (fração da barra) | erro médio 7,1 pts | **0,8 pt** em 56 torres |
| Cartas na mão (deck conhecido) | 53 % · 40 % de mãos duplicadas | **99 %** (107/108) · **0** duplicadas |
| Relógio da partida | erro médio 7,25 s | **exato** em 55/56 (avaliação deixando a partida de fora) |
| Telas fora de batalha vistas como `IN_MATCH` | 18/18 | **0/18** |
| Detecções sem carta (`UNKNOWN`) | 26,6 % | **0,65 %** |
| Velocidade máxima rastreada | 25,6 tiles/s | **3,8 tiles/s** |

**Gate 3 ao vivo (MuMu, 260 frames passivos):** nenhum vazamento de torre, nenhuma entidade fora da grade, nenhuma mão duplicada; relógio, elixir e fase corretos em todos os frames conferidos; pipeline com 55–58 ms de latência média (P95 ≤ 63 ms) na RX 580.

> F1/mAP, acurácia de time e IDF1/MOTA **não** são declarados: exigem o dataset anotado `datasets/aegiscr_val_v1`, ainda inexistente.

<div align="center">
<img src="docs/assets/inspector_live_hud.jpg" alt="Inspetor ao vivo com a mão de cartas, relógio e unidades rastreadas" width="900"/>
<br/><sub>Ao vivo aos 2:25: Tombstone, Graveyard e esqueletos inimigos, Cannon aliado, mão estabilizada e telemetria do pipeline.</sub>
</div>

## 🚀 Início rápido

Com o MuMu Player 12 aberto e uma partida do Clash Royale na tela:

```powershell
$env:AEGIS_ADB_PATH = "D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe"
python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --max-frames 60 --own-deck THE_LOG,HOG_RIDER,FIREBALL,ICE_SPIRIT,CANNON,SKELETONS,MUSKETEER,ICE_GOLEM --tower-level 13 --out-dir "$env:TEMP\aegiscr_diag"
```

O inspetor só lê o vídeo; o resumo (`diagnostic_summary.json`) e os painéis `.diag.png` ficam em `--out-dir`.

## 📦 Instalação

**Requisitos:** Windows 10/11, Python 3.11+, MuMu Player 12, GPU com DirectML (testado numa AMD RX 580 8 GB).

```powershell
git clone https://github.com/eobarretooo/AegisCR.git
cd AegisCR
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,dml]"
```

**Assets locais (não versionados — modelos e arte do jogo):**

| Asset | Caminho esperado | Origem |
|---|---|---|
| Detector YOLO11s + classificador de lado | `Referencias/RoyaleBot/runs/yolo11_v3/` | `yolo11s_cr.onnx`, `side_cls_32.onnx`, `yolo11s_cr.names.json` |
| Templates de cartas | `Referencias/Hasty-CR/vendor/ClashRoyaleBuildABot/clashroyalebuildabot/images/cards/` ou `AEGISCR_CARD_TEMPLATES` | imagens do ClashRoyaleBuildABot |
| Dígitos do relógio | `Referencias/aegiscr_eval/clock_digits.npz` ou `AEGISCR_CLOCK_TEMPLATES` | `python scripts/build_clock_digit_templates.py` |
| Catálogo de cartas (código gerado, já versionado) | `aegiscr/contracts/card_catalog.py` | `python scripts/gen_card_catalog.py` a partir do `cards_stats.json` do ClashAI |

Sem os templates, as cartas saem `UNKNOWN` (com aviso); sem os dígitos, o relógio cai para o tempo decorrido com confiança baixa.

## ⚙️ Configuração

```python
from aegiscr.contracts.primitives import CanonicalCardID as C
from aegiscr.vision.hud import FastHUD
from aegiscr.vision.pipeline import VisionPipeline

deck = [C.THE_LOG, C.HOG_RIDER, C.FIREBALL, C.ICE_SPIRIT, C.CANNON, C.SKELETONS, C.MUSKETEER, C.ICE_GOLEM]
pipeline = VisionPipeline(own_deck=deck, hud=FastHUD(deck=deck, tower_level=13))
```

| Parâmetro | Efeito |
|---|---|
| `own_deck` | Trava o leitor da mão nas suas 8 cartas e marca toda carta de fora do deck como inimiga. |
| `tower_level` | HP máximo das torres (níveis 11 e 13 verificados na tela). |
| `AEGIS_ADB_PATH` | ADB do MuMu — não use o `HD-Adb.exe` do BlueStacks. |

## 📖 Uso

```python
state = pipeline.update(raw_frame)          # RawFrame vindo da captura
state.screen_state, state.hud_valid         # IN_MATCH / MATCH_OVER / UNKNOWN
state.time_remaining_s, state.phase         # relógio lido na tela, x2 pelo selo
state.ally_elixir, state.reserved_elixir    # elixir visível e comprometido em ações
state.hand, state.upcoming_card             # cartas, custo e disponibilidade
state.towers                                # HP das 6 torres
state.entities                              # unidades rastreadas em tiles 18x32
state.belief                                # elixir e deck estimados do oponente
```

Inspecionar uma gravação:

```powershell
python -m aegiscr.vision.inspector --recorded-dir Referencias\RoyaleBot\runs\live_frames\match_20261123_005933 --max-frames 40 --out-dir "$env:TEMP\aegiscr_rec"
```

Testes (a suíte adversarial roda separada — junto com `tests` ela é ignorada):

```powershell
python -m pytest tests
python -m pytest tests/audit_phase3_adversarial.py
```

## 🗂️ Estrutura

```text
aegiscr/
├── capture/      # captura H.264 do MuMu via ADB, gravações, triple buffer
├── contracts/    # schemas (MatchState…), geometria da arena, catálogo de cartas
├── state/        # BeliefTracker, PendingActionLedger, MatchStateManager
├── vision/       # detector, HUD (torres, mão, elixir, relógio), tracker, pipeline, inspetor
└── sim/          # adaptador RoyaleSim
scripts/          # geração do catálogo e dos dígitos do relógio
tests/            # unitários, ground truth visual e suíte adversarial
docs/             # arquitetura, auditorias, remediação, validação (índice em docs/README.md)
```

## 🔒 Limites do projeto

- Percepção **externa**: nada de leitura de memória, injeção, hooks ou Frida.
- Validações são **passivas**: nenhum toque, swipe ou comando de jogo.
- Modelos, arte do jogo e gravações privadas ficam fora do Git.

## 🗺️ Roadmap

- [x] Fases 1–2 — contratos, captura, estado e simulação
- [x] Fase 3 — visão computacional, auditoria independente e remediação P0/P1 com validação ao vivo
- [ ] Dataset anotado `aegiscr_val_v1` (≥ 300 frames) para F1, acurácia de time e IDF1/MOTA
- [ ] P2/P3 — oclusão com coasting, HP das unidades, NMS de unidades empilhadas, desempenho assíncrono
- [ ] Fase 4 — compreensão tática (bloqueada até autorização)

## 🙏 Referências

Técnicas estudadas (reimplementadas, sem cópia de código): [KataCR](https://github.com/wty-yy/KataCR) (MIT), ClashRoyaleBuildABot (MIT), Hasty-CR (MIT), RoyaleGym, RoyaleBot. Dados de cartas: clashroyale.fandom.com (CC BY-SA) via ClashAI. O runtime usa só ONNX Runtime + OpenCV, sem dependência do Ultralytics (AGPL-3.0) em execução. Clash Royale é marca da Supercell; este projeto não é afiliado a ela.

## 📄 Licença

Repositório privado, ainda sem licença definida — todos os direitos reservados ao autor.
