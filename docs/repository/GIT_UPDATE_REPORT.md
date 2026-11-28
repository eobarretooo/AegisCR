# Relatório de Auditoria Git e Atualização Segura — Etapa 2 (`AegisCR`)

Data: `2026-11-27` `[VERIFICADO]`  
Escopo: Todos os **7 repositórios Git de nível raiz** sob `C:\Users\Renan\IA-Clash\Referencias\`, verificação formal de ausência de `.git` em `RoyaleBot/` e `runs/`, e inventário dos **2 repositórios Git aninhados** em `Hasty-CR/vendor/` `[VERIFICADO]`.

Política estrita de segurança aplicada em 100% dos repositórios `[VERIFICADO]`:
1. `git fetch --all --prune` executado em modo não-destrutivo sobre a working tree.
2. **Proibição absoluta** de `git reset --hard`, `git checkout --`, `git clean`, rebase ou sobrescrita de qualquer modificação local.
3. Atualização (`git merge --ff-only`) autorizada **exclusivamente** quando: (a) working tree 100% limpa, (b) fast-forward puro possível, e (c) diff de commits entrantes inspecionado previamente e comprovado seguro/não-quebrante.
4. Reauditoria técnica conduzida sempre sobre o estado efetivo pós-Etapa 2.

---

## 1. Resumo Executivo Consolidado `[VERIFICADO]`

| Repositório | Remote `origin` | Branch / Clone | Estado Local (Working Tree) | Ahead / Behind (antes) | SHA Antes | SHA Depois | Ação Executada |
|---|---|---|---|---|---|---|---|
| **`ClashAI`** | `https://github.com/vegetableleaf/ClashAI.git` | `main...origin/main` (shallow, 1 commit) | **100% limpa** | `0 / 0` | `d0bf72928e788a69e9b249e945da7d1f4f502501` | `d0bf72928e788a69e9b249e945da7d1f4f502501` | `fetch`; já atualizado — mantido intacto `[VERIFICADO]` |
| **`ClashRoyaleBuildABot`** | `https://github.com/Pbatch/ClashRoyaleBuildABot.git` | `main...origin/main` | **SUJA** (15 mod `+406/-81`, 3 untracked) | `0 / 3` (`origin/main` = `1101189`) | `b7053dc5cac2e0d93514fec3bac133aab19e5716` | `b7053dc5cac2e0d93514fec3bac133aab19e5716` | `fetch`; **NÃO mesclado** (dirty + 8 arqs conflitantes + breaking Android 14+) `[VERIFICADO]` |
| **`cr-memory-reader`** | `https://github.com/vegetableleaf/cr-memory-reader` | `main...origin/main` (completo, 18 commits) | **100% limpa** | `0 / 0` | `9af94ca2f273ce526dda6256bdbd5d5555fb82d4` | `9af94ca2f273ce526dda6256bdbd5d5555fb82d4` | `fetch`; já atualizado — mantido intacto `[VERIFICADO]` |
| **`crforge`** | `https://github.com/voonhous/crforge` | `main...origin/main` (completo) | **100% limpa** | `0 / 0` | `c41d50bb4f35ed548e39d115b4a273bf21d49729` | `c41d50bb4f35ed548e39d115b4a273bf21d49729` | `fetch`; já atualizado — mantido intacto `[VERIFICADO]` |
| **`Hasty-CR`** | `https://github.com/hastylmao/Hasty-CR` | `strategic-ai` sem upstream (shallow; `main` local em `ac4ef71`) | **SUJA** (18 mod `+770/-193`, 13 untracked) | `0 / 2` vs `origin/main` (`f9a0c4c`) | `ac4ef71194167e97f34550fc91c026b6d707a0cd` | `ac4ef71194167e97f34550fc91c026b6d707a0cd` | `fetch`; **NÃO mesclado** (dirty + reescrita upstream deletando `sim/`, visão, studio e 107 testes) `[VERIFICADO]` |
| **`KataCR`** | `https://github.com/wty-yy/KataCR` | `master...origin/master` | **SUJA** (14 mod `+649/-107`, 1 untracked + 3 gitignored) | `0 / 0` | `36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8` | `36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8` | `fetch`; já no mesmo SHA remoto — modificações Windows/DirectML preservadas intactas `[VERIFICADO]` |
| **`RoyaleGym`** | `https://github.com/RoyaleGym/RoyaleGym.git` | `main...origin/main` (shallow) | **100% limpa** | `0 / 3` antes (`0 / 0` depois) | `bb414649a76853ff0a0930951b56491ebb3b351f` | **`94954478204c3d4cc9e4166b53932ce3bf8b91d5`** | **ATUALIZADO via `git merge --ff-only origin/main`** (3 commits só-docs, 6 `.md`, `+20/-18`) `[VERIFICADO]` |
| **`RoyaleBot`** | *(Não-Git)* | — | Sem `.git` (só `.gitignore` e `.pytest_cache/.gitignore`) | N/A | N/A | N/A | Verificada ausência de `.git`; preservado somente leitura `[VERIFICADO]` |
| **`runs/`** | *(Não-Git)* | — | 8 logs `.jsonl` em `runs/live_logs/` | N/A | N/A | N/A | Sem `.git`; preservado somente leitura `[VERIFICADO]` |
| **`Hasty-CR/vendor/ClashRoyaleBuildABot`** | `https://github.com/Pbatch/ClashRoyaleBuildABot.git` | `HEAD detached` (local `main` em `6ad4bf9`) | **100% limpa** | N/A (aninhado vendor) | `f89ecbf309e698cb9fccdfb64a6ff2a930e6541e` | `f89ecbf309e698cb9fccdfb64a6ff2a930e6541e` | Preservado intacto (cópia vendorizada consumida pelo `Hasty-CR` e fallback `RoyaleBot`) `[VERIFICADO]` |
| **`Hasty-CR/vendor/CRBot-public`** | `https://github.com/krazyness/CRBot-public.git` | `main...origin/main` | **100% limpa** | N/A (aninhado vendor) | `d5579c395f3ef2c1869e9d25f83917325e2e0865` | `d5579c395f3ef2c1869e9d25f83917325e2e0865` | Preservado intacto (checkout vendorizado) `[VERIFICADO]` |

---

## 2. Detalhamento por Repositório

### 2.1 `RoyaleGym` — Único Repositório Atualizado (`--ff-only`) `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/RoyaleGym/RoyaleGym.git`, `* main` → `origin/main` (shallow clone).
- **Estado pré-atualização:** working tree 100% limpa (`## main...origin/main [behind 3]`), SHA `bb414649a76853ff0a0930951b56491ebb3b351f`.
- **Commits remotos entrantes inspecionados:**
  1. `543637c` — `docs: re-stamped on royalesim 0.1.57`
  2. `709d3f2` — `docs: re-stamped on royalesim 0.1.58`
  3. `9495447` — `docs: re-stamped on royalesim 0.1.59`
- **Análise de risco / diff:** apenas **6 arquivos Markdown em `docs/`** alterados (`+20/-18` linhas: `docs/guide.md`, `docs/site/pages/cheatsheets/game-values.md`, `docs/site/pages/clash-royale/configuration-objects/state-mutators.md`, `docs/site/pages/it-doesnt-work.md`, `docs/site/pages/pieces/engine.md`, `docs/site/pages/pieces/environments.md`). Zero alterações em código Python, contratos ou `pyproject.toml`.
- **Ação e resultado:** executado `git merge --ff-only origin/main` → novo SHA `94954478204c3d4cc9e4166b53932ce3bf8b91d5`, working tree limpa (`0/0`).
- **Reauditoria pós-atualização:** toda a auditoria de 14 pontos de `RoyaleGym` foi executada já sobre `9495447`, confirmando que os avisos de incompatibilidade de snapshot banks (`royalesim <=0.1.56` vs `0.1.57/0.1.58`) refletem exatamente a documentação atualizada `[VERIFICADO]`.

### 2.2 `ClashRoyaleBuildABot` — Preservado Intacto (Dirty + Conflitos + Breaking Upstream) `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/Pbatch/ClashRoyaleBuildABot.git`, `* main` → `origin/main`; SHA `b7053dc5cac2e0d93514fec3bac133aab19e5716` (`Pb update (#288)`). `git fetch --all --prune` podou a branch remota obsoleta `origin/pb_update` e avançou `origin/main` para `1101189` (`0 ahead / 3 behind`).
- **Modificações locais preservadas (15 modificados `+406/-81` + 3 untracked):**
  - *15 modificados:* `api/schemas.py`, `bot/bot.py`, `constants/device_screen.py`, `constants/screenshot.py`, `detectors/elixir_reader.py`, `detectors/onnx_model.py`, `detectors/screen_detector.py`, `detectors/state_reader.py`, `detectors/timer_reader.py`, `detectors/tower_hp_reader.py`, `detectors/unit_detector.py`, `detectors/unit_tracker.py`, `emulator.py`, `game/units.py`, `main.py` — implementam calibração MuMu 720×1280 sem cutout, `adb exec-out` H.264 576px, filtros anti-ruído PT-BR/HP/OT, `hp_frac` real, limite `intra_op_num_threads=4`, e flags CLI `--external --deck hog26 --unit-detector yolo11 --gpu --collect-frames`.
  - *3 untracked:* `clashroyalebuildabot/bot/tactical_policy.py` (650L), `clashroyalebuildabot/detectors/yolo11_unit_detector.py` (599L), `tests/test_tactical_policy.py` (129L), além de `config.yaml` e `debug/bot.log` (gitignored).
- **Commits remotos entrantes (`b7053dc..1101189`, 39 arquivos tocados):**
  1. `687bd2b` (`Pb update (#291)`, 29 arqs, `+1025/-451`): substitui `screenrecord` + PyAV por servidor Java `jpeg-server.jar` (**exige Android 14+**, erro `E013` em Android inferior — risco direto de quebra no MuMu Player 12 / Android 12 `[HIPÓTESE]`), limita loop a 10 FPS e força `wm size 720x1280`.
  2. `1867065` (`feat: track opponents deck (#292)`, 16 arqs, `+1327/-180`): adiciona `detectors/opponent_deck.py` (185L) para rastreamento de deck/ciclo adversário (vale estudar sem mesclar!).
  3. `1101189` (`feat(web): show the annotated screenshot instead of the map (#293)`, 3 arqs, `+154/-233`).
- **Conflito direto:** **8 arquivos locais modificados** sobrepõem-se aos commits entrantes (`api/schemas.py`, `bot/bot.py`, `constants/device_screen.py`, `detectors/state_reader.py`, `detectors/tower_hp_reader.py`, `detectors/unit_detector.py`, `detectors/unit_tracker.py`, `emulator.py`).
- **Ação:** **nenhum pull/merge**; SHA mantido em `b7053dc` com 100% do trabalho local intacto `[VERIFICADO]`.

### 2.3 `Hasty-CR` — Preservado Intacto (Dirty + Reescrita Destrutiva em `origin/main`) `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/hastylmao/Hasty-CR`, branch local `* strategic-ai` (sem upstream; `main` local também em `ac4ef71194167e97f34550fc91c026b6d707a0cd`, shallow).
- **Modificações locais preservadas (18 modificados `+770/-193` + 13 untracked):**
  - *18 modificados:* `run.ps1`, `studio.ps1`, `scripts/{cr_bot,emulator,evaluate_pilot}.py`, `scripts/studio/capture.py`, `scripts/brain/{cards,experience,policy,rl_policy,spellinfo}.py`, `sim/{clone,env,runner,selfplay,train_ppo,vecenv}.py`, `tests/test_rl_policy.py`.
  - *13 untracked:* `docs/INITIAL_AUDIT.md`, `reports/baseline/gs_v2_ppo_best_seed9000.json`, `reports/eval_gs_v2_ppo_best.json`, `scripts/brain/giant_sparky.py`, `tests/test_giant_sparky.py`, e 8 templates PNG em `scripts/brain/card_refs/` (suporte completo a Giant Sparky, Heroic Hurl e PPO online pós-partida).
- **Commits remotos entrantes (`ac4ef71..origin/main` `f9a0c4c`, 2 commits):**
  1. `027b72d` (`Rewrite README for offline research; replace old simulator code with the live reader, league trainer and shadow search` — **783 arquivos, `+16.690 / -6.066.308` linhas**): **deleta** integralmente `sim/`, `src/`, `calibration/`, `scripts/brain/`, `scripts/studio/`, `run.ps1`, 107 testes e relatórios locais, substituindo pelo stack Gen-3 baseado em leitor de memória + `tools/league/` + shadow search.
  2. `f9a0c4c` (`Use the new logo and bring back the showcase GIFs and videos`).
- **Ação:** **nenhum pull/merge**; SHA preservado em `ac4ef71` com todas as 3 gerações locais e a branch `strategic-ai` 100% intactas `[VERIFICADO]`.

### 2.4 `KataCR` — Preservado Intacto (Já no SHA Remoto + Port Windows Local) `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/wty-yy/KataCR`, `* master` → `origin/master`; SHA `36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8` (`update readme`), **`0 ahead / 0 behind`** após `git fetch --all --prune`.
- **Modificações locais preservadas (14 modificados `+649/-107` + 1 untracked + 3 gitignored):** port completo para Windows + MuMu 12 + ONNX DirectML + JAX CPU + PaddleOCR PT-BR (`combo_detect.py`, `ckpt_manager.py`, `paddle_ocr.py`, `env/utils.py`, `interact_env.py`, `sar_daemon.py`, `eval.py`, `reward_builder.py`, `constant.py`, `visual_fusion.py`, `ffmpeg/format_conversion.py`, `perceptron/utils.py`, `data_display.py`, `utils/__init__.py`) + `run_katacr.bat` (untracked) + `tests/test_windows_smoke.py`, `runs/` (501,2 MiB), `logs/` (59,55 MiB) (gitignored).
- **Ação:** sem commits entrantes e working tree suja; mantido 100% intacto em `36ceb9f` `[VERIFICADO]`.

### 2.5 `crforge` — Limpo e Sincronizado `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/voonhous/crforge`, `* main` → `origin/main` (clone completo); SHA `c41d50bb4f35ed548e39d115b4a273bf21d49729` (`chore: revert the team battle changes (#910, #912 to #915) (#916)`).
- **Estado:** working tree 100% limpa, `0 ahead / 0 behind` após `git fetch --all --prune`.
- **Ação:** já atualizado — mantido intacto em `c41d50bb` `[VERIFICADO]`.

### 2.6 `ClashAI` — Limpo e Sincronizado `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/vegetableleaf/ClashAI.git`, `* main` → `origin/main` (shallow, 1 commit); SHA `d0bf72928e788a69e9b249e945da7d1f4f502501` (`Update README.md`, `2026-11-13`).
- **Estado:** working tree 100% limpa, `0 ahead / 0 behind` contra `origin/main` (existem 9 branches experimentais remotos não rastreados + tag `research-frozen-2026-08-26`, inspecionados via `git ls-remote`).
- **Ação:** já atualizado em `main` — mantido intacto em `d0bf729` `[VERIFICADO]`.

### 2.7 `cr-memory-reader` — Limpo e Sincronizado `[VERIFICADO]`
- **Remote / Branch:** `origin = https://github.com/vegetableleaf/cr-memory-reader`, `* main` → `origin/main` (clone completo, 18 commits); SHA `9af94ca2f273ce526dda6256bdbd5d5555fb82d4` (`Update hook to grab complete list of entities at once`, `2026-08-25`).
- **Estado:** working tree 100% limpa, `0 ahead / 0 behind`.
- **Ação:** já atualizado — mantido intacto em `9af94ca` `[VERIFICADO]`.

### 2.8 Artefatos Não-Git e Checkouts Aninhados `[VERIFICADO]`
- **`RoyaleBot/`**: busca recursiva por `.git*` (excluindo `.venv`) encontrou apenas `.gitignore` e `.pytest_cache/.gitignore` — **não é repositório Git** (confirmado também em `.superpowers/sdd/2026-11-23-ghost-pool-hog26/progress.md:2`).
- **`runs/`**: diretório simples sem `.git` contendo 8 arquivos `.jsonl` em `runs/live_logs/`.
- **`Hasty-CR/vendor/ClashRoyaleBuildABot`**: repositório Git aninhado, `HEAD detached at f89ecbf309e698cb9fccdfb64a6ff2a930e6541e`, working tree limpa; **não tocado** (evita quebrar ativos de `Hasty-CR` e `RoyaleBot`).
- **`Hasty-CR/vendor/CRBot-public`**: repositório Git aninhado, `main...origin/main` em `d5579c395f3ef2c1869e9d25f83917325e2e0865`, working tree limpa; **não tocado**.

---

## 3. Confirmação de Integridade e Reauditoria Pós-Etapa 2 `[VERIFICADO]`

- **Zero operações destrutivas executadas** em todos os 7 repositórios raiz + 2 vendor checkouts + `RoyaleBot/` + `runs/`.
- **Verificação independente confirmada** pelo agente `@verifier` (`#17`): todas as working trees sujas (`ClashRoyaleBuildABot`, `KataCR`, `Hasty-CR`) permanecem 100% preservadas, os repositórios limpos permanecem íntegros, e o único avanço (`RoyaleGym` `bb41464 -> 9495447`) foi estritamente `fast-forward` de documentação validado antes da conclusão da Etapa 1/3 `[VERIFICADO]`.
