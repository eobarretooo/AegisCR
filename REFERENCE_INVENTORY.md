# Inventário Completo de Referências e Ambiente do Host (`AegisCR`)

Data: `2026-11-27` `[VERIFICADO]`  
Raiz inventariada: `C:\Users\Renan\IA-Clash\Referencias\` (somente leitura; nenhuma modificação executada nos artefatos de referência) `[VERIFICADO]`.

Legenda de evidência:
- **`[VERIFICADO]`**: confirmado diretamente em disco, saída Git, inspeção in-memory de `.zip` (`zipfile` + `sha256`), leitura de código/logs ou queries CIM/Registro/Python no host.
- **`[DOCUMENTADO]`**: descrito em README/docs/comentários sem validação empírica independente local.
- **`[HIPÓTESE]`**: inferência técnica fundamentada.
- **`[DESCONHECIDO]`**: dado indisponível localmente.

---

## 1. Tabela Resumo Consolidada — Raiz de `C:\Users\Renan\IA-Clash\Referencias\`

Totais na raiz de `Referencias\`: **9 diretórios** (7 repositórios Git + 1 projeto não-Git `RoyaleBot` + 1 pasta `runs/`) e **7 arquivos standalone** (`start_royale_ai.ps1` + 6 arquivos `.zip`), além de **2 checkouts Git aninhados** em `Hasty-CR\vendor\` `[VERIFICADO]`.

| Item | Tipo | Status Git | Linguagens / Runtimes | Arquivos / Tamanho (`excl. .git/.venv` \| `total`) | Papel / Propósito | Status de Conformidade (ToS / Anti-Cheat) | Tag |
|---|---|---|---|---|---|---|---|
| **`ClashAI`** | Projeto Git | Limpo, shallow (`main` @ `d0bf729`, `0/0`) | Python 3.10+, PyTorch, JPype, YAML | `195` arqs (`6,17 MB`) \| `225` (`7,67 MB`) | Pipeline Deep IL (Transformer `S1`/`GenModel`) → PPO/PFSP League + `degrade()` + `MatchMemory` + `cf_credit` + `rl_gate`. Sem código CV/live no repo. | **Conforme** (contrato estritamente público, sem leitura de memória) | `[VERIFICADO]` |
| **`ClashRoyaleBuildABot`** | Projeto Git | **Suja** (`main` @ `b7053dc`, `0 ahead / 3 behind`, 15 mod + 3 untracked) | Python 3.12, ONNX Runtime (DirectML `.venv`), FastAPI, FastMCP, PyAV, JS | `185` arqs (`31,04 MB`) \| `10.810` (`1.090,67 MB`) | Captura ADB H.264 + 5 ONNX leves (HUD/unidades) + API REST/WS/MCP + `TacticalPolicy` local + wrapper local `Yolo11UnitDetector`. | **Conforme** (percepção 100% visual + ADB) | `[VERIFICADO]` |
| **`cr-memory-reader`** | Projeto Git | Limpo, completo (`main` @ `9af94ca`, `0/0`) | Python 3.10+, JS (Frida), C17 (ELF x86_64), PowerShell, Bash | `46` arqs (`12,00 MB`) \| `75` (`23,74 MB`) | Protótipo passivo de leitura de memória (`Frida` ARM64 em Null's Royale `13.300.6` e `/proc/<pid>/mem` Scudo x86_64). Sem atuação/IA. | **NÃO-CONFORME** (Frida / `/proc/<pid>/mem` / root — uso restrito a referência acadêmica de schema) | `[VERIFICADO]` |
| **`crforge`** | Projeto Git | Limpo, completo (`main` @ `c41d50bb`, `0/0`) | Java 21 (Gradle `9.8.2`), Python `>=3.10` (`jpype1`), LibGDX, ONNX Runtime | `1.132` arqs (`25,38 MB`) \| `1.163` (`65,40 MB`) | Simulador 1v1 determinístico **tick-exact** (`100,0%` em `20.763` jogos) orientado a tabelas (`16.635.8`), ambiente vetorizado zero-copy e `ReplayLabeller`. | **Conforme** (simulador offline; exige fornecimento legal de `-Pcrforge.assetSource`) | `[VERIFICADO]` |
| **`Hasty-CR`** | Projeto Git | **Suja / divergente** (`strategic-ai` @ `ac4ef71`, 18 mod + 13 untracked; `2 behind origin/main` destrutivo) | Python 3.12, PyTorch, C POSIX x86_64, PyQt6, PowerShell | `2.447` arqs (`4.115,63 MB`) \| `2.687` (`5.025,39 MB`) | 3 gerações coexistentes: `ChimeraPipeline` (Gen 1), simulador Python 213 cartas + PPO/Transformer + bot live CV/Giant Sparky (Gen 2) e leitor `/proc/mem` + `royalesim` (Gen 3). | **Parcial** — Gen 1/2 **Conformes**; Gen 3 (`hcr_reader.c` `/proc/<pid>/mem`) **NÃO-CONFORME** | `[VERIFICADO]` |
| **`KataCR`** | Projeto Git | **Suja** (`master` @ `36ceb9f`, `0/0`, 14 mod + `run_katacr.bat` + `runs/`/`logs/` gitignored) | Python 3.11, PyTorch/Ultralytics, JAX/Flax/Orbax, PaddleOCR, ONNX DirectML | `245` arqs (`612,11 MB`) \| `39.133` (`3.173,00 MB`) | Bot CV não-embarcado portado localmente para Windows/DirectML/PT-BR: gerador sintético SAM, dual `YOLOv8l` (`padding_belong`), `CRBYTETracker` e `StARformer` (Offline RL). | **Conforme** (100% visão computacional + ADB) | `[VERIFICADO]` |
| **`RoyaleBot`** | Projeto **Não-Git** | **Sem `.git`** (apenas `.gitignore` e `.pytest_cache/.gitignore`) | Python 3.12, PyTorch CPU, ONNX DirectML, `royalegym`/`royalesim` (`.venv`), Notebooks Colab | `5.358` arqs (`1.065,15 MB`) \| `27.862` (`2.185,17 MB`) | Bot Hog 2.6 sobre `RoyaleSim`: YOLO11s v3 DirectML, `SimObsBridge`/`RoyaleGymBridge`, clone 5k + PPO/Liga, régua `ghosts.py` e cliente híbrido `play_via_crbab.py`. | **Conforme** (percepção 100% visual + simulador offline) | `[VERIFICADO]` |
| **`RoyaleGym`** | Projeto Git | **Limpo — Atualizado (`--ff-only`)** (`main`: `bb41464 -> 9495447`, `0/0`) | Python `>=3.12`, NumPy, Gymnasium, PettingZoo, `msgspec` (bridge para `royalesim` Rust) | `251` arqs (`18,68 MB`) \| `321` (`35,26 MB`) | Camada modular de ambientes RL (17 módulos, 1.127 testes), `PlacementOracle`, `ElixirLaw`, `MatchMemory`, `OpponentPool` PFSP/Elo e `MockEngine`. | **Conforme** (framework de simulação offline) | `[VERIFICADO]` |
| **`runs/`** | Artefatos de log | Não-Git | JSONL | `8` arqs (`0,73 MB`) | `runs\live_logs\`: 8 logs reais de `RoyaleBot/live.py` (`21–22/11/2026`), gravados fora de `RoyaleBot/` antes da correção do CWD relativo (`ENGINEERING_LOG.md:152`). | **Conforme** (telemetria local) | `[VERIFICADO]` |
| **`start_royale_ai.ps1`** | Launcher PS1 | Não-Git | PowerShell | `1` arq (`2.458 B`) | Orquestrador unificado que sobe CRBAB (`http://127.0.0.1:8000`) + `RoyaleBot/play_via_crbab.py` (4 paths absolutos quebrados pós-migração). | **Conforme** (orquestração local HTTP/ADB) | `[VERIFICADO]` |
| **`*.zip` (6 arquivos)** | Bundles de modelos | Não-Git | ONNX, Safetensors, JSON | `6` arqs (`111,30 MB` somados) | Backups compactados de checkpoints RL (`g1`, `g2`, `v3`) e modelos YOLO11s (`v1/vision`, `v2`, `v3`) — **100% byte-idênticos** via SHA-256 a `RoyaleBot\runs\*`. | **Conforme** (pesos treinados offline) | `[VERIFICADO]` |

---

## 2. Checkouts Git Aninhados (`Hasty-CR\vendor\`) `[VERIFICADO]`

O diretório `Hasty-CR\vendor\` contém 2 repositórios Git aninhados independentes (de 5 originalmente listados na documentação do `Hasty-CR`), ambos preservados intactos:

| Checkout Aninhado | Remote `origin` | Branch / Estado | HEAD SHA | Papel / Observação |
|---|---|---|---|---|
| `Hasty-CR\vendor\ClashRoyaleBuildABot` | `https://github.com/Pbatch/ClashRoyaleBuildABot.git` | `HEAD detached at f89ecbf` (limpo; branch local `main` em `6ad4bf9`) | `f89ecbf309e698cb9fccdfb64a6ff2a930e6541e` (`docs: add LuShadowX as a contributor for code (#285)`) | Cópia vendorizada mais antiga do CRBAB; fornece pesos ONNX `units_M_480x352.onnx`, `side.onnx`, `constants.py` e ícones `images/cards/*.jpg` consumidos pelo `Hasty-CR` e pelo fallback legado `--vision cpu` do `RoyaleBot`. `[VERIFICADO]` |
| `Hasty-CR\vendor\CRBot-public` | `https://github.com/krazyness/CRBot-public.git` | `main...origin/main` (limpo) | `d5579c395f3ef2c1869e9d25f83917325e2e0865` (`Fix roboflow links on README`) | Checkout de referência secundário mantido sob `vendor/` do `Hasty-CR`. `[VERIFICADO]` |

---

## 3. Inventário dos 6 Pacotes `.zip` Standalone (Inspeção In-Memory via SHA-256) `[VERIFICADO]`

Nenhum `.zip` foi extraído; todas as entradas e arquivos JSON foram lidos em memória via Python `zipfile` e comparados por hash SHA-256 com os diretórios extraídos em `Referencias\RoyaleBot\runs\*`:

| Arquivo `.zip` (raiz `Referencias\`) | Tamanho | Timestamp | Entradas Internas e SHA-256[:16] | Metadados Verificados | Paridade com `RoyaleBot\runs\*` |
|---|---:|---|---|---|---|
| **`league_hog26_g1.zip`** | `1.892.916 B` | `2026-11-22 22:04` | `league_hog26_g1/actor.safetensors` (`2.040.988 B`, `232a0e2a6ab8d0f9`), `policy.json` (`37f2e8741b0f1b0a`), `environment.json` (`cea80b29291613df`) | Ator CNN `64×4` (`509.021` params, `factored`, `stride=2`), `num_cards=145`, `vec=2513`, `spatial=[20,32,18]`, `n_actions=2305`, `decision_ms=500`, `obs_cls=NoisySpatialObsBuilder`, `obs_digest=8405ec84...`, `cards_vintage=15.535.29`, `reveal=all False`. | **IDENTICAL (3/3)** em `runs\league_hog26_g1\` |
| **`league_hog26_g2.zip`** | `1.892.879 B` | `2026-11-23 14:18` | `league_hog26_g2/actor.safetensors` (`2.040.988 B`, `e8b90ca9b7baf4a8`), `policy.json` (`37f2e8741b0f1b0a`), `environment.json` (`cea80b29291613df`) | Mesmos `policy.json` e `environment.json` do `g1`; pesos do checkpoint de 2M passos parado pelas travas de ritmo. | **IDENTICAL (3/3)** em `runs\league_hog26_g2\` |
| **`royalebot_hog26_v3.zip`** | `8.014.935 B` | `2026-11-21 23:40` | `human_clone_hog26_v3/{actor.safetensors (33181ff1...), probe.safetensors (27,86 MB), policy.json, environment.json, spec.json}` + `ppo_hog26_v3/{actor.safetensors (2d66f2bb...), policy.json, environment.json}` | Ambos em `SpatialObsBuilder` **limpo** (`obs_digest=7debd224...`). `spec.json` comprova **4 épocas** (`validation_nll=[0.878241, 0.637322, 0.62125, 0.611714]`, `4.319.988` linhas). | **IDENTICAL (8/8)** em `runs\human_clone_hog26_v3\` e `runs\ppo_hog26_v3\` |
| **`royalebot_yolo11_vision.zip`** | `33.874.938 B` | `2026-11-22 10:01` | `yolo11s_cr.onnx` (`38.241.557 B`, `e09603d5647693ef`), `yolo11s_cr.names.json` (`20979e52298f3801`), `side_cls_32.onnx` (`1.151.901 B`, `32cd06d03c1d0603`), `side_cls_32.meta.json` (`ec12b89bed89ec68`) | **YOLO11s v1 (KataCR)**: **201 classes** (`king-tower`..`pad_belong`). `side_cls_32.meta.json`: `{"crop": 32, "pad_scale": 1.25, "val_acc": 0.9765}`. | **IDENTICAL (4/4)** em `runs\yolo11_vision\` |
| **`royalebot_yolo11_v2.zip`** | `32.793.214 B` | `2026-11-23 05:19` | `yolo11s_cr.onnx` (`38.253.053 B`, `f14cd1f6d6c17760`), `yolo11s_cr.names.json` (`084267f5cc2d7900`) | **YOLO11s v2 (sintético, reprovado)**: **208 classes** (`archer`..`terry`, sem classes de torres/barras/UI). Sem `side_cls_32`. | **IDENTICAL (2/2)** em `runs\yolo11_v2\` (pasta local adiciona cópias idênticas de `side_cls_32.*` do v1) |
| **`royalebot_yolo11_v3.zip`** | `32.834.294 B` | `2026-11-23 10:11` | `yolo11s_cr.onnx` (`38.345.349 B`, `f7e174eefb434840`), `yolo11s_cr.names.json` (`7e5f2bbaf6133fe5`) | **YOLO11s v3 (base KataCR + sintéticos de cartas novas, padrão atual)**: **267 classes** (208 v2 + 59 KataCR/UI/pad). Sem `side_cls_32`. | **IDENTICAL (2/2)** em `runs\yolo11_v3\` (pasta local adiciona cópias idênticas de `side_cls_32.*` do v1) |

- **Pacotes `.zip` adicionais internos em `RoyaleBot\` `[VERIFICADO]`**:
  - `RoyaleBot\league_bundle.zip` (`5.725.364 B`, 22 entradas): bundle de upload para Colab (9 scripts core + 3 `assets/` + 10 arquivos de `runs/{ppo,human_clone}_hog26_v3_noisy/`); 22/22 byte-idênticos aos arquivos em disco.
  - `RoyaleBot\runs\mumu_dataset.zip` (`131.557.216 B`, 1.823 entradas: 909 `.jpg`, 913 `.txt`, 1 `yolo11s_cr.names.json`): snapshot anterior da pasta `runs\mumu_dataset\` (que contém 2.000 `.jpg` + 2.000 `.txt` + 1 `.json`).

---

## 4. Inventário de `Referencias\runs\live_logs\` (8 Arquivos) e `start_royale_ai.ps1` `[VERIFICADO]`

### 4.1 `Referencias\runs\live_logs\` (8 arquivos `.jsonl`, `728.112 B` totais)
- **Origem**: gravados por `RoyaleBot/live.py` em `2026-11-21 23:47`–`2026-11-22 01:05` quando executado a partir do diretório pai antes da correção de path relativo (`docs/ENGINEERING_LOG.md:152`). Nenhum dos 8 arquivos é duplicado em `RoyaleBot\runs\live_logs\` (que contém outros **167 arquivos**: 56 `match_*.jsonl`, 76 `crbab_*.jsonl`, 18 `.png`, 16 `.out` e `results.csv`) `[VERIFICADO]`.
- **Resumo operacional dos 8 arquivos `[VERIFICADO]`**:
  - **4 falsos positivos de tela de menu/pós-jogo** (`234736`, `235046`, `235311`, `235612` — este último travado por **346,48 s / 889 ticks** com `elixir=0.19`, 0 jogadas e `483` `enemy_plays` alucinados).
  - **4 partidas reais de `hog_2_6`** (`234745`: 170,1s, 34 jogadas; `235056`: 129,9s, 20 jogadas; `235328`: 158,0s, 26 jogadas; `010432`: 47,5s, 10 jogadas — já com `foe_dets` e `min_foe_y`): total de 90 jogadas com **0 Fireball**, ciclos medianos `169,6–187,4 ms` (picos `>1.066 ms`), `pol_ms` `6,7–13,2 ms`, `enemy_plays` inflados até `342` antes do filtro de flicker, e todas encerradas com `own_hp=[1.0, 0.0, 0.0]` (`min own_king = 0,19–0,21`).

### 4.2 `Referencias\start_royale_ai.ps1` (`2.458 B`, 58 linhas, `2026-11-26 22:34`)
- **Função**: orquestra a fusão **CRBAB (corpo HTTP em `127.0.0.1:8000`) + RoyaleBot (`play_via_crbab.py`, cérebro neural+heurístico)**, aceitando `-UnitDetector {yolo11,crbab}`, `-Model`, `-NoGpu`, `-NoCollect`, `-Headless` (`start_royale_ai.ps1:11-58`) `[VERIFICADO]`.
- **Path drift verificado pós-migração para `Referencias\`**: todos os 4 caminhos absolutos (`L14`, `L21`, `L24`, `L25`) apontam para `c:\Users\Renan\IA-Clash\{ClashRoyaleBuildABot,RoyaleBot}` (`Test-Path == False`), exigindo correção caso venha a ser reexecutado como referência `[VERIFICADO]`.
- **Reconciliação de telemetria**: as 76 partidas `RoyaleBot\runs\live_logs\crbab_*.jsonl` somam exatamente **`1.752` jogadas**, batendo 1:1 com as **`1.752` jogadas externas** registradas em `ClashRoyaleBuildABot\debug\bot.log` `[VERIFICADO]`.

---

## 5. Snapshot de Hardware e Ambiente Local do Host `[VERIFICADO]`

Coletado via queries somente-leitura (`Win32_Processor`, `Win32_VideoController`, Registro 64-bit `qwMemorySize`, `Win32_ComputerSystem`, `Win32_OperatingSystem`, `Win32_LogicalDisk`, e inspeção de binários/venvs):

| Dimensão | Especificação Real Verificada `[VERIFICADO]` | Nota Crítica / Impacto no `AegisCR` |
|---|---|---|
| **Sistema Operacional** | **Microsoft Windows 10 Pro**, versão `10.0.19045`, build `19045` | Corrige a afirmação incorreta de "Windows 11" em `RoyaleBot/README.md:48,223` e `ENGINEERING_LOG.md:13`. |
| **CPU** | **AMD Ryzen 5 5500X3D** (6 núcleos físicos / 12 threads, base `3001 MHz`) | Adequado para inferência CPU de políticas leves (`<=10 ms`) e simulação moderada; insuficiente para treino PPO em escala (`~3k steps/min` `[DOCUMENTADO]`). |
| **GPU** | **AMD Radeon RX 580 2048SP** (`0x6FDF`, driver `31.0.21912.14`), **8 GB VRAM** (`qwMemorySize`; WMI `AdapterRAM` trunca em 4 GB `uint32`). GPU virtual secundária: `MuMuPlayer Virtual Display Adapter` (`22.3.52.447`). **`nvidia-smi` ausente / `torch.cuda.is_available() == False`.** | **Sem CUDA / sem ROCm Windows.** Inferência visual local via **ONNX Runtime DirectML** (`DmlExecutionProvider`, ~20–33 ms para YOLO11s 640px, estável sem `WHEA-18` em modelos ~38 MB); **treino pesado (YOLO, BC, PPO/League) requer GPU NVIDIA na nuvem**. |
| **Memória RAM** | **15,89 GB** totais (`~7,79 GB` livres no snapshot) | Restringe paralelismo local de workers e cache RAM de datasets grandes. |
| **Armazenamento** | `C:` `476,28 GB` (`115,94 GB` livres) · `D:` `119,24 GB` (`44,45 GB` livres) (~`160,39 GB` livres totais) | Suficiente para código, modelos ONNX e datasets curados; shards maciços devem ficar na nuvem. |
| **Python Sistema** | `Python 3.12.0` (`AppData\...\Python312\python.exe`; `py` launcher tem `3.15` como default) | `torch==2.15.0+cpu`, `onnxruntime==1.32.0` (**sem DirectML**), `cv2==4.13.0`, `numpy==2.4.6`, `ultralytics==8.4.216`, `scipy==1.17.1`, `pytest==9.2.0`. Pacotes `royale*` ausentes no sistema. |
| **`RoyaleBot\.venv`** | `Python 3.12.0` | **Contém os 5 pacotes `royale*` instalados localmente**: `royalegym==0.1.31`, `royalesim==0.1.55`, `royalelearn==0.5.26`, `royaleimitate==0.2.17`, `royaleviser==0.1.2`, além de **`onnxruntime-directml==1.24.4` (`DmlExecutionProvider`)**, `torch==2.15.0+cpu`, `opencv-python==5.1.0.95`, `gymnasium==1.4.0`, `safetensors==0.8.0`, `msgspec==0.22.0`, `pyarrow==26.0.1`, `pytest==9.2.0`. |
| **`CRBAB\.venv`** | `Python 3.12.0` | **`onnxruntime-directml==1.24.4` (`DmlExecutionProvider`, `CPUExecutionProvider`)**, `fastapi==0.165.0`, `fastmcp==4.2.6`, `av==19.0.2`, `scipy==1.18.1` (`pytest` ausente). |
| **Ferramentas & Compiladores** | `adb` (`1.0.41` / `37.0.1` WinGet + MuMu ADB em `D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe`), **`scrcpy 4.1`** (WinGet), `git`, `uv`, `rustc`, `cargo`, `dotnet`, `node`, `ffmpeg`. Ausentes: `gcc`, `clang`, `cmake`, `ninja`, `conda`, `mamba`. | Pronto para captura `scrcpy`/ADB e builds Rust/Python (`uv`); para rodar `crforge` localmente será necessário JDK 21 (além dos assets `-Pcrforge.assetSource`). |
