# AegisCR — Registro Formal de Mudanças Arquiteturais (Architecture Changes)

> **Documento**: Architecture Changes Log (Fases 1 e 2)  
> **Status**: Aprovado e Homologado  
> **Data**: 27 de Novembro de 2026

---

## 1. Registro de Decisões e Alterações

### AC-01: Adoção de Dataclasses Nativas com `slots=True` no Core
- **Decisão**: Utilizar `@dataclass(slots=True, frozen=True)` nativo do Python 3.12 em vez de bibliotecas pesadas externas (como Pydantic) para os schemas de estado de alta frequência (`EntityState`, `TowerState`, `TilePoint`, `MatchState`).
- **Justificativa (Ponytail)**: Reduz o consumo de memória em ~40%, zera dependências externas no core, acelera a instanciação em 3 a 5 vezes e mantém a estrita imutabilidade e tipagem estática sem overhead de metaprogramação.
- **Impacto**: Nenhuma quebra de contrato; round-trips e validações em tempo de teste executam em menos de 2 segundos.

### AC-02: Promoção do `RoyaleSim 0.1.55` a Motor de Bootstrap (Fases 1 a 6)
- **Decisão**: Substituir a dependência Day-1 do `crforge` pelo `RoyaleSim 0.1.55` empacotado nativamente como extensão Python/C.
- **Justificativa**: Conforme documentado no `TECHNICAL_BLOCKERS.md` e ADR-001, o `crforge` exige download proprietário de assets (`-Pcrforge.assetSource`) e possui incompatibilidade com o JDK 27 do host. O `RoyaleSim` já se encontra instalado e testado a < 1,4 ms por micro-cenário, permitindo avanço imediato sem bloqueios.
- **Impacto**: `crforge` permanece no roadmap como atualização de alta fidelidade para a Fase 7.

### AC-03: `AtomicTripleBuffer` como Primitiva Obrigatória de Captura
- **Decisão**: Substituir o padrão com race condition do CRBAB (leitura e escrita compartilhada de frames HD/SD sob lock único) por um buffer triplo atômico (`Write`, `Ready`, `Read`) com condition variable e controle de idade via `monotonic_ns`.
- **Justificativa**: Garante que o produtor de vídeo a 30–60 FPS nunca seja bloqueado pela inferência do modelo, e que frames obsoletos (> 100 ms) sejam descartados automaticamente, impedindo que a IA jogue com imagens antigas.
- **Impacto**: Comprovado sob teste de estresse a ~500 FPS com zero tearing e zero deadlocks.

### AC-04: Implementação do Patch de Vazamento de Invisibilidade
- **Decisão**: Implementar no `RoyaleSimBootstrapAdapter` um filtro configurável (`patch_invisibility_leak=True`) que intercepta e mascara tropas inimigas com os bits `STATUS_BIT_INVISIBLE` e `STATUS_BIT_HIDDEN`.
- **Justificativa**: A auditoria do `RoyaleGym` comprovou que `obs.py:2836-2850` vazava as coordenadas de unidades furtivas (Fantasma Real e Tesla oculta). O patch restaura o cumprimento estrito do *fog-of-war*.
- **Impacto**: Validado experimentalmente no teste `test_invisibility_leak_patch_isolation`.

### AC-05: Travamento de Elixir no `PendingActionLedger` no Estado `SENT`
- **Decisão**: Debitar o custo esperado da carta de `effective_ally_elixir` imediatamente ao despachar o toque ADB (`mark_sent`), em vez de esperar a confirmação visual da tropa (1,0 a 1,5 s depois).
- **Justificativa**: Evita o clássico problema de *double-spend* em que agentes reativos jogam múltiplas cartas caras em sequência porque o número do elixir ainda não foi visualmente atualizado pela barra do jogo.
- **Impacto**: Validado no teste `test_effective_elixir_deducts_reserved` e em cenários com múltiplas ações simultâneas.
