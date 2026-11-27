# AegisCR — Relatório Técnico da Fase 2: Infraestrutura de Captura, Estado e Simulação

> **Fase**: Fase 2 — Infraestrutura de Captura e Estado  
> **Status**: Concluído e Validado  
> **Data**: 27 de Novembro de 2026  
> **Componentes**: `aegiscr.capture`, `aegiscr.state`, `aegiscr.sim`

---

## 1. Escopo e Objetivos da Fase 2

A Fase 2 estabelece os subsistemas fundamentais de aquisição sensorial, rastreamento de estado e simulação determinística:
1. **Captura Desacoplada e Segura**: Resolver de forma definitiva a condição de corrida (*race condition*) identificada no CRBAB entre frames de baixa e alta resolução através do `AtomicTripleBuffer`.
2. **Ciclo de Vida de Ações e Gestão de Elixir**: Implementar o `PendingActionLedger` para gerenciar a latência física de deploy (1,0 a 1,5 s entre o comando e a aparição da tropa), impedindo gasto duplo de elixir (*double-spend*).
3. **Modelagem de Crença (Fog-of-War)**: Reconstruir o ciclo de cartas e o elixir adversário sem trapacear nem vazar coordenadas de tropas invisíveis.
4. **Bootstrap do Simulador**: Integrar o `RoyaleSim 0.1.55` com isolamento e aplicar o patch que corrige o vazamento de tropas invisíveis documentado no `RoyaleGym`.

---

## 2. Detalhamento dos Componentes Implementados

### 2.1 `AtomicTripleBuffer` (`aegiscr/capture/triple_buffer.py`)
- **Arquitetura de Três Slots**:
  - `Slot 0 (Write)`: Reservado exclusivamente para a thread produtora de captura gravar novos frames.
  - `Slot 1 (Ready)`: Armazena o frame completo mais recente pronto para leitura.
  - `Slot 2 (Read)`: Reservado para a thread consumidora de inferência visual ler o frame sem risco de sobrescrita.
- **Troca Atômica de Ponteiros**:
  - A troca entre `Write` e `Ready` ocorre em tempo $O(1)$ protegida por mutex, sem copiar memória de imagem.
  - A thread produtora nunca é bloqueada por atrasos na thread de inferência visual.
- **Controle de Idade e Descarte de Frames Obsoletos**:
  - Ao requisitar um frame via `get_latest_frame(max_age_ms=100.0)`, o buffer calcula a idade com base no relógio monotônico (`monotonic_ns`).
  - Se a idade do frame exceder o limiar de obsolescência, o frame é **descartado imediatamente** (`stale_reads += 1`), retornando `None` e impedindo a IA de tomar decisões com base em imagens defasadas.
- **Métricas Integradas**:
  - Rastreamento em tempo real de frames publicados, frames consumidos, frames descartados (*dropped*), leituras obsoletas (*stale*), FPS instantâneo e latência média em milissegundos.
- **Validação sob Estresse Concorrente**:
  - Submetido ao teste `test_multithreaded_producer_consumer_stress` com produtor gerando frames a ~500 FPS e múltiplos consumidores lendo simultaneamente.
  - **Zero tearing de dados**, zero exceções de concorrência e integridade de pixels comprovada a 100%.

### 2.2 `PendingActionLedger` (`aegiscr/state/pending_ledger.py`)
- **Máquina de Estados de 5 Estágios**:
  ```text
  [PLANNED] ---> [SENT] ---> [CONFIRMED]
                   |
                   +-------> [REJECTED]
                   |
                   +-------> [EXPIRED]
  ```
- **Reserva Atômica de Elixir (Prevenção de Gasto Duplo)**:
  - Ao transicionar uma ação para `SENT` (`mark_sent`), o custo esperado da carta é imediatamente somado a `reserved_elixir`.
  - O elixir efetivo disponível para novas decisões passa a ser:
    $$\text{Elixir Efetivo} = \max(0.0, \text{Elixir Real} - \text{Elixir Reservado})$$
  - Impede que o bot jogue outra carta de 4 de elixir enquanto o Corredor enviado ainda estiver no ar.
- **Confirmação Visual com Raio de Tolerância**:
  - O método `check_confirmations` varre as entidades aliadas detectadas pela visão. Se uma entidade compatível com o `card_id` aparecer a um raio $\le 3.0$ tiles do alvo após decorrida a latência física mínima de deploy ($\ge 150$ ms), a ação é marcada como `CONFIRMED` e o elixir reservado é finalizado.
- **Expiração Automática e Reembolso de Elixir**:
  - Se a ação permanecer no estado `SENT` por tempo superior a `action_timeout_ms` (ex.: 2,5 s) sem confirmação visual, o método `expire_stale_actions` marca a ação como `EXPIRED`, registra o motivo de falha e **reembolsa imediatamente o elixir reservado**.

### 2.3 `BeliefTracker` (`aegiscr/state/belief_tracker.py`)
- **Descoberta do Deck Adversário**:
  - 8 slots de cartas inicializados com o token `CanonicalCardID.UNKNOWN`.
  - À medida que tropas inimigas são identificadas, os slots desconhecidos são preenchidos progressivamente, sem duplicatas.
- **Fila FIFO de Ciclo (4 Cartas)**:
  - Mantém o histórico das últimas 4 cartas jogadas pelo adversário para determinar quais cartas estão fora de rotação.
- **Deduplicação de Spawns Multi-Unidades**:
  - Tropas de enxame (ex.: 3 Esqueletos ou 5 Goblins da Gangue) geram múltiplas caixas delimitadoras na visão simultaneamente.
  - O `BeliefTracker` possui uma janela de deduplicação temporal (1,2 s): ao detectar a aparição de Esqueletos, debita o custo de 1 elixir apenas uma vez, ignorando as demais entidades idênticas no mesmo instante.
- **Estimativa Intervalar de Elixir `[min, mode, max]`**:
  - Acumula passivamente conforme a fase da partida:
    - 1x Elixir: $+1.0$ elixir a cada $2.8$ s.
    - 2x Elixir: $+1.0$ elixir a cada $1.4$ s.
    - 3x / Morte Súbita: $+1.0$ elixir a cada $0.93$ s.
  - Debita o custo conhecido da carta ao registrar o spawn, mantendo os limites sempre travados no intervalo $[0.0, 10.0]$.
- **Conformidade Estrita com Fog-of-War**:
  - Não armazena nem expõe coordenadas de tropas furtivas/invisíveis antes de sua revelação no jogo.

### 2.4 `RoyaleSimBootstrapAdapter` (`aegiscr/sim/royalesim_adapter.py`)
- **Integração com Motor Nativo**:
  - Conecta diretamente ao `royalesim 0.1.55` e `royalegym 0.1.31` instalados no ambiente local.
  - Executa simulações determinísticas a 20 Hz (50 ms por tick) convertendo comandos canônicos `ActionCommand` em `DeployCommand` em tempo sub-milissegundo.
- **Patch de Vazamento de Invisibilidade (Isolado e Testado)**:
  - *Problema Original Identificado no RoyaleGym*: O gerador de observações `obs.py:2836-2850` expunha as posições $x, y$ de unidades inimigas mesmo quando os bits `STATUS_BIT_INVISIBLE` (1 << 1) ou `STATUS_BIT_HIDDEN` (1 << 2) estavam ativos no Fantasma Real ou na Tesla subterrânea.
  - *Implementação do Patch*: Quando `patch_invisibility_leak = True`, o adaptador intercepta e filtra completamente qualquer entidade inimiga em estado de invisibilidade ou ocultação, impedindo vazamento de informação privilegiada.
  - *Modo Não-Patcheado*: Pode ser desativado (`patch_invisibility_leak = False`) para reproduzir o comportamento anterior em testes comparativos.
- **Suporte a Modo Mock**:
  - Fallback automático para simulação simulada (*mock*) caso executado em ambientes sem as bibliotecas nativas instaladas, garantindo execução de testes em qualquer sistema operacional.

---

## 3. Evidências de Teste e Validação

Foram executados 19 testes específicos da Fase 2, divididos em quatro suítes:

### `tests/test_phase2_capture_buffer.py`
- `test_single_thread_publish_and_consume`: Publicação e leitura atômica sem tear.
- `test_stale_frame_discard`: Descarte automático de frames com idade superior a 20 ms.
- `test_multithreaded_producer_consumer_stress`: Estresse multithread a ~500 FPS, zero tearing e zero race conditions.
- `test_synthetic_source_lifecycle`: Ciclo de vida da fonte sintética (start/generate/stop).

### `tests/test_phase2_pending_ledger.py`
- `test_planned_to_sent_to_confirmed_lifecycle`: Ciclo completo de ação com confirmação visual a 3 tiles de tolerância.
- `test_action_timeout_expiration_and_refund`: Expiração por timeout a 1,0 s e reembolso imediato do elixir travado.
- `test_explicit_action_rejection`: Rejeição explícita com estorno de elixir.
- `test_invalid_transitions_fail_closed`: Rejeição de transições inválidas e IDs duplicados.

### `tests/test_phase2_belief_tracker.py`
- `test_initial_state`: Inicialização do deck inimigo com 8 slots `UNKNOWN`.
- `test_deck_discovery_and_deduplication`: Registro de carta e ajuste correto de elixir.
- `test_multi_unit_spawn_deduplication`: Deduplicação de enxame de esqueletos debitando 1 de elixir apenas uma vez.
- `test_passive_elixir_generation`: Geração exata de 1 de elixir a cada 2,8 s em fase 1x.
- `test_effective_elixir_deducts_reserved`: Dedução do elixir em trânsito no cálculo de cartas disponíveis na mão.

### `tests/test_phase2_royalesim.py`
- `test_mock_adapter_fallback`: Execução determinística em modo mock.
- `test_invisibility_leak_patch_isolation`: **Comprovação experimental do patch de invisibilidade**:
  - Com patch ativado: Unidades inimigas com `STATUS_BIT_INVISIBLE` e `STATUS_BIT_HIDDEN` são filtradas (2 entidades visíveis).
  - Com patch desativado: Todas as 4 entidades são expostas (reproduzindo o vazamento do RoyaleGym).
- `test_native_royalesim_execution_if_installed`: Execução ao vivo de 20 ticks (1 s) no motor nativo `royalesim` local com sucesso.

### `tests/test_phase2_edge_cases.py`
- `test_multiple_in_flight_actions_with_mixed_outcomes`: 3 ações simultâneas em voo (Hog, Esqueletos, Mosqueteira) com desfechos mistos (confirmação, rejeição e expiração), validando o saldo residual de elixir.
- `test_opponent_deck_overflow_capped_at_8`: Estabilidade do deck ao receber mais de 8 cartas distintas e rotação da fila FIFO.
- `test_multi_consumer_consistency`: Três threads consumidoras lendo concorrentemente do mesmo buffer triplo sem falhas.

**Resultado da Fase 2**: **19 testes executados / 19 aprovados (100% de sucesso)**.
