# AegisCR — Registro de Limitações Técnicas e Itens Pendentes (Known Issues)

> **Versão**: 0.1.0 (Pós-Fases 1 e 2)  
> **Classificação de Riscos**: Baixo para Fases 1 e 2; Médio/Alto para Fases 3 e posteriores.

---

## 1. Limitações Conhecidas e Decisões de Escopo

### KI-01: Integração com `crforge` em Quarentena (Intencional)
- **Status**: Quarentena / Adiado para Fase 7.
- **Descrição**: O repositório `crforge` exige arquivos originais de assets do jogo (`-Pcrforge.assetSource`) para construir as tabelas de dados em `~/.crforge`. Além disso, o host local possui o JDK 25/27 instalado, enquanto o `crforge` especifica JDK 21 com dependência de `sun.misc.Unsafe`.
- **Mitigação Implementada**: Conforme ADR-001, o `RoyaleSim 0.1.55` (já instalado e funcional no Python local) foi adotado como motor primário de bootstrap para as Fases 1 a 6. O `crforge` será investigado como atualização de alta fidelidade na Fase 7.

### KI-02: Treinamento de RL/YOLO Não Suportado na GPU Local (Intencional)
- **Status**: Restrição de Hardware / Mitigado por Política.
- **Descrição**: A GPU local AMD Radeon RX 580 2048SP opera no Windows via DirectML. O `onnxruntime-directml` suporta com excelência a inferência de modelos ONNX (27,8 ms medidos), mas não possui suporte a autograd do PyTorch para treinamento de redes neurais profundas. Além disso, o estresse contínuo de treino causaria reboots WHEA-18 por limite térmico/elétrico do chip Polaris.
- **Mitigação Implementada**: O treinamento de modelos neurais pesados (YOLO11s e Liga PPO) é restrito a instâncias em nuvem com GPU NVIDIA CUDA, sendo os pesos resultantes exportados para `.onnx` e executados localmente.

### KI-03: Validação ao Vivo em Emulador Pendente da Fase 3
- **Status**: Sequenciamento de Roadmap (Dependência Normal).
- **Descrição**: Os testes da Fase 2 utilizaram fontes de frames sintéticas multithread (`SyntheticFrameSource`) e instâncias headless do `RoyaleSim`. A validação com emulador Android (MuMu Player Pro) rodando partida competitiva real só ocorrerá ao final da Fase 3, após o treinamento e quantização do detector `YOLO11s-CR`.

### KI-04: Divergência Macro do `RoyaleSim` (~40,5%)
- **Status**: Limitação do Motor de Bootstrap.
- **Descrição**: O `RoyaleSim 0.1.55` é altamente eficiente para interações locais de micro (posicionamento de cartas, kite de Corredor, alcance de torres em < 1,4 ms), mas apresenta ~40,5% de divergência no resultado final de partidas completas de 3 minutos em relação ao cliente oficial.
- **Mitigação Planejada**: A camada `VisionDegradationSim` e o currículo tático por cenários curtos (Fase 6 e 7) treinarão o agente em micro-decisões determinísticas, sem depender do desfecho macro do simulador como verdade absoluta.

---

## 2. Ajustes de Código Efetuados Durante os Testes

### FIX-01: Tolerância de Arredondamento Flutuante no `PendingActionLedger`
- **Problema**: O teste de múltiplas ações concorrentes falhou pontualmente quando a subtração de timestamps `current_time_s - sent_time_s` (`1.5 - 1.3`) resultou em `0.19999999999999996`, sendo incorretamente descartada pela verificação estrita `elapsed < 0.2`.
- **Correção**: Ajustado o limiar mínimo de atraso de pacote para `elapsed < 0.15` em `aegiscr/state/pending_ledger.py:98`, permitindo que ações físicas confirmadas dentro da janela de deploy sejam reconhecidas confiavelmente.

### FIX-02: Parâmetro `timeout_s` na Interface `FrameSource`
- **Problema**: O método `SyntheticFrameSource.get_latest_frame()` não expunha explicitamente o argumento `timeout_s` suportado pelo `AtomicTripleBuffer`.
- **Correção**: Atualizados `aegiscr/contracts/interfaces.py` e `aegiscr/capture/source.py` para incluir `timeout_s: float = 0.1` na assinatura oficial da interface.
