# Especificação de Design — SDK Genérico de BOT (ML / RL) para Jogos

> **Status:** Validado em brainstorming (pré-implementação)  
> **Workspace alvo:** `e:\IA`  
> **Data:** 2026-11-26

---

## 1. Resumo de Entendimento

- **O que será construído:** Um SDK/módulo genérico de **BOT baseado em Machine Learning / Reinforcement Learning** para ser embutido em diferentes projetos de jogos, composto por um **pipeline de treinamento em Python (PyTorch)** e um **runtime nativo de inferência embarcada em Rust com interface C-ABI**, conectados por uma ponte binária genérica de ambiente.
- **Por que existe:** Permitir criar bots (inimigos, aliados, NPCs e oponentes) que aprendem a jogar cada projeto usando um contrato único de observação, ação e máscara, evitando reescrever infraestrutura de IA e integração a cada novo jogo.
- **Para quem é:** Desenvolvedor(es) de jogos próprios no ecossistema **Rust / C++ / Unreal / engines nativas** que desejam treinar políticas de RL offline em Python e executá-las em tempo real embarcadas no jogo.
- **Escopo funcional da v1:**
  - Observações por **estado estruturado** (vetores/sensores: posição, HP, raycasts, cooldowns, estado de grid/tabuleiro).
  - Ações **discretas, multi-discretas, contínuas e híbridas**, com suporte estrito a **action masking** (máscara de ações válidas/disponíveis).
  - Suporte a **múltiplos agentes/bots na mesma partida** (cooperativos ou competitivos, com inferência em lote).
  - **Inspeção de probabilidades de ação** e **log estruturado da tomada de decisão** com base na distribuição de probabilidades.
- **Perfil de desempenho e escala:** Inferência pensada para **60 FPS em CPU por padrão** (50–100+ bots simultâneos, orçamento alvo < 2 ms por tick com *batching* e `decision_interval_ticks` configurável), escalando para **alta densidade (centenas+ de bots) com aceleração em GPU sob demanda** (agnóstica de fabricante via DirectML no Windows, extensível a CUDA/ROCm) e *fallback* automático para CPU; determinismo por `seed` em avaliação.
- **Critério de sucesso da v1:** Validar o **mesmo SDK** em **2 jogos-exemplo de gêneros opostos** (`arena_2d` em tempo real multiagente e `tactical_turn` por turnos com *action masking* dinâmico) mais um consumidor mínimo em C/C++ via FFI (`c_ffi_demo`), cobrindo treino em Python → exportação ONNX → inferência nativa em Rust → integração C-ABI, superando consistentemente uma política aleatória válida em ambos os jogos.
- **Não-objetivos explícitos (fora da v1):**
  - Visão por pixels / CNNs a partir de frames renderizados.
  - Bots conversacionais baseados em LLM.
  - Treinamento pesado rodando dentro da partida em produção.
  - Automação para jogos de terceiros sem API oficial ou qualquer mecanismo de evasão de anticheat.

---

## 2. Premissas Explícitas e Requisitos Não Funcionais

1. **Hardware GPU agnóstico de fabricante:** No ambiente local foi detectada uma **AMD Radeon RX 9060 XT (Windows)**. A aceleração de GPU não deve depender exclusivamente de CUDA/NVIDIA; prioriza-se **DirectML** no Windows (suporta AMD, NVIDIA e Intel), mantendo a arquitetura aberta para CUDA/ROCm no futuro.
2. **Toolchains no ambiente:** `Python 3.12` e `uv` estão disponíveis localmente; `rustc`/`cargo` e compiladores C/C++ ainda não estão instalados e serão instalados via Antigravity (instância aberta com permissão de administrador) na etapa de preparação da implementação.
3. **Segurança e integridade de modelos:** O runtime embarcado carrega exclusivamente formatos declarativos de grafo e pesos (`model.onnx` + `bot_manifest.json` validado por `model_sha256`), nunca desserialização com execução arbitrária de código (como `pickle`). Todas as entradas e saídas passam por validação de dimensões, verificação de `NaN`/`Inf` e aplicação estrita da máscara de ações.
4. **Confiabilidade e segurança na fronteira FFI:** Nenhuma função C-ABI pode permitir que um `panic` atravesse para C/C++ (`std::panic::catch_unwind` obrigatório). Erros retornam códigos explícitos (`BotStatus`) e falhas em tempo de execução acionam um **fallback seguro** (ex.: `default_safe_action`) sem travar o loop do jogo.
5. **Manutenibilidade:** Projeto *greenfield* em `e:\IA` organizado como monorepo modular, separando contratos agnósticos, backend ONNX, ponte de treino, camada FFI, pacote Python e jogos-exemplo.
6. **Variação de comportamento na v1:** Dificuldade e variação entre bots são controladas inicialmente por seleção de checkpoints e ajuste de temperatura/modo (`Greedy` vs. `Stochastic { temperature }`).

---

## 3. Decision Log Completo

| # | Decisão | Alternativas Consideradas | Justificativa |
|---|---------|---------------------------|---------------|
| D1 | **Módulo embarcado de Game AI** (NPCs, inimigos, aliados, oponentes) | Bot externo de QA; híbrido; assistente LLM | Reutilização direta dentro de múltiplos projetos de jogos próprios |
| D2 | **Paradigma ML / RL** (treino Python + inferência embarcada) | Game AI clássica (BT/Utility/GOAP); busca (MCTS); treino 100% nativo | Usa ecossistema maduro de RL em Python (PyTorch) com execução nativa leve |
| D3 | **Runtime nativo em Rust com C-ABI (`cbindgen`)** | C++20 puro; Rust puro sem FFI | Segurança de memória no núcleo + uso direto em Rust, C++, Unreal e outras engines |
| D4 | **Observações estruturadas + ações discretas/contínuas + action masking + multiagente** (sem pixels na v1) | Single-agent apenas; visão por pixels (CNN); só turnos | Cobre tempo real e turnos com alta performance e escopo enxuto |
| D5 | **60 FPS CPU padrão + GPU sob demanda (agnóstico de fabricante)** | CPU-only; GPU exclusiva CUDA | Atende 50–100+ bots em CPU e escala com a **AMD RX 9060 XT** via DirectML + fallback |
| D6 | **Inspeção de probabilidades e log estruturado de decisão (`DecisionInspector`)** | Apenas ação final; replay completo pesado | Permite auditar a tomada de decisão por probabilidade/entropia com custo quase zero quando desligado |
| D7 | **Abordagem A: ONNX-First (`ort` CPU + DirectML) atrás do trait `InferenceBackend`** | `burn` + `wgpu` (SafeTensors); motor duplo desde a v1 | Evita duplicar arquiteturas entre Python/Rust, aproveita DirectML e respeita YAGNI |
| D8 | **Ponte binária local via TCP loopback (`bot-bridge`)** | PyO3 direto (só Rust); Shared Memory customizada | Funciona identicamente para jogos Rust, C++ e Unreal na v1 com baixa complexidade |
| D9 | **PPO em PyTorch com normalização embutida no ONNX e saída em `logits`/`mean+log_std`** | SAC/DQN; aplicar softmax/sampling dentro do ONNX | Elimina divergência de pré-processamento e dá ao Rust controle total de máscara, temperatura, seed e log de probabilidades |
| D10 | **Fallback seguro e FFI *panic-free* (`catch_unwind` + `BotStatus`)** | Abortar processo; retornar ação não validada | Impede travamentos no loop do jogo diante de `NaN`, máscara zerada ou falha de driver GPU |
| D11 | **Validação com 2 jogos-exemplo opostos (`arena_2d` + `tactical_turn`) + `c_ffi_demo`** | 1 jogo apenas; só testes sintéticos | Comprova empiricamente a genericidade do SDK em tempo real, turnos e C-ABI |

---

## 4. Design Final

### 4.1 Arquitetura Geral e Estrutura do Monorepo

O sistema separa **definição do jogo**, **treinamento (offline)** e **inferência embarcada (runtime)** por meio de um contrato único de observações, ações e máscaras. O jogo integra o SDK uma única vez e opera em dois modos:

```text
[MODO TREINO - Offline]
Jogo (Rust / C++ / Unreal) ──► SDK Nativo (BridgeClient) ◄── IPC Binário ──► Trainer Python (PyTorch RL)
                                                                                   │
                                                                    Exporta artefato validado
                                                                                   ▼
                                                                 model.onnx + bot_manifest.json
[MODO PRODUÇÃO - Embarcado]                                                        │
Jogo (Rust / C++ / Unreal) ──► SDK Nativo (BotRuntime: ort CPU/DirectML + DecisionLog) ◄──┘
```

**Estrutura planejada em `e:\IA`:**

- `crates/bot-core/` — Contratos agnósticos (`BotSpec`, espaços de observação/ação, `ActionMask`, trait `InferenceBackend`, amostragem, determinismo e `DecisionInspector`/`DecisionLog`). Sem dependência de engine ou ONNX.
- `crates/bot-runtime-ort/` — Implementação do `InferenceBackend` via `ort` (ONNX Runtime: sessão CPU padrão + sessão DirectML sob demanda, extensível a CUDA/ROCm).
- `crates/bot-bridge/` — Protocolo binário local (cliente/servidor) sobre TCP loopback para conectar qualquer jogo nativo ao trainer Python.
- `crates/bot-ffi/` — Camada C-ABI (`cdylib`/`staticlib`) e geração automática de `gamebot.h` via `cbindgen` para C++/Unreal/outras engines.
- `python/gamebot_train/` — Pacote Python 3.12 (`uv`) com ambiente vetorizado, PPO multiagente com *action masking*, avaliação determinística e exportação ONNX + manifesto.
- `examples/arena_2d/` — Jogo-exemplo 1: arena 2D em tempo real multiagente.
- `examples/tactical_turn/` — Jogo-exemplo 2: combate tático em grid por turnos com *action masking* dinâmico.
- `examples/c_ffi_demo/` — Consumidor mínimo em C/C++ validando `gamebot.h`, inferência em lote e inspeção de probabilidades.
- `docs/` — Especificação de design e guias de integração.

---

### 4.2 Contrato Genérico (`bot_manifest.json` + `BotSpec`), Runtime Rust e Fronteira C-ABI

#### Contrato Versionado (`bot_manifest.json` + `BotSpec`)
Cada política exportada acompanha um manifesto JSON validado no carregamento:
- `schema_version`: versão do contrato do manifesto.
- `model_sha256`: hash SHA-256 do arquivo `.onnx` correspondente, verificado antes de criar sessões.
- `obs_dim`: dimensão do vetor `f32` de observação (normalização embutida no próprio grafo ONNX).
- `action_spec`: `Discrete(n)`, `MultiDiscrete([n_1, ...])`, `Continuous { dim, low, high }` ou `Hybrid`.
- `action_mask_size`: obrigatório quando há cabeças discretas mascaráveis (`1` = ação válida, `0` = bloqueada).
- `action_labels`: rótulos legíveis das ações discretas para o log de decisão.
- `default_safe_action`: ação padrão segura usada em fallbacks.

#### Componentes do Runtime (`bot-core` + `bot-runtime-ort`)
- **`InferenceBackend` (trait):** `infer_batch(obs_flat, batch_size) -> Result<RawPolicyOutput>`.
- **`OrtBackend`:** mantém sessão **CPU** por padrão e, quando habilitado, sessão **DirectML** (GPU na AMD Radeon RX 9060 XT e demais GPUs Windows). Roteia automaticamente com base em `gpu_batch_threshold` (ex.: CPU para lotes menores, GPU para alta densidade) e executa *fallback* automático para CPU se a sessão GPU falhar.
- **`BotRuntime`:** coordena múltiplos `AgentId` em lote, gerencia `decision_interval_ticks` (reutilizando a última ação nos frames intermediários a 60 FPS), controla `seed` determinística via `ChaCha8Rng` e seleciona `PolicyMode::Greedy` ou `PolicyMode::Stochastic { temperature }`.

#### Fronteira C-ABI (`bot-ffi` → `gamebot.h`)
- Handles opacos criados e destruídos explicitamente (`bot_runtime_create`, `bot_runtime_destroy`).
- Chamada principal em lote usando buffers pré-alocados do chamador (zero alocações no *hot path*):
  `bot_runtime_step_batch(handle, obs_ptr, mask_ptr, batch_size, out_actions_ptr, out_debug_ptr)`.
- Todas as funções FFI são protegidas por `std::panic::catch_unwind`, validam ponteiros/dimensões e retornam `BotStatus` explícito.

---

### 4.3 Pipeline de Treino Python, Ponte Binária (`bot-bridge`) e Exportação ONNX

#### Ponte Binária Genérica (`bot-bridge`)
Protocolo binário enxuto sobre **TCP loopback (`127.0.0.1`)** com *framing* por tamanho (`u32` + payload compacto):
- `Handshake` — valida `protocol_version` e `BotSpec` (impede treinar contra contrato incompatível).
- `Reset(seed)` → retorna `agent_ids`, observações iniciais e `action_mask`.
- `Step(actions_batch)` → retorna `(obs, rewards, terminated, truncated, next_mask)`.
- `Close` — encerra o worker com limpeza ordenada.

O trainer Python pode lançar **N workers *headless* em paralelo** para coleta vetorizada de experiências.

#### Treinamento RL (`python/gamebot_train/`, Python 3.12 + `uv`)
- Algoritmo padrão da v1: **PPO em PyTorch** (arquitetura MLP modular com interface preparada para recorrência no futuro).
- Suporte a **invalid action masking** (logits inválidos recebem $-\infty$ antes do *softmax*), ações contínuas (Gaussiana limitada) e híbridas.
- **Multiagente com *parameter sharing*** e suporte a *self-play* contra checkpoints congelados.
- Estatísticas de normalização (`RunningMeanStd`) embutidas como primeiro bloco do grafo ONNX na exportação, evitando divergência entre treino e produção.
- Treino em `cpu` por padrão para MLPs compactas, com opção explícita de GPU quando benéfico.

#### Exportação Validada (`model.onnx` + `bot_manifest.json`)
- O grafo ONNX recebe `obs [B, obs_dim]` com eixo `batch_size` dinâmico e produz **saídas brutas da política** (`logits` para discretas; `mean` e `log_std` para contínuas).
- Não há RNG nem amostragem dentro do ONNX: o runtime Rust controla máscara, temperatura, `seed` e inspeção de probabilidades sem reexportação.
- O exportador executa verificação automática de paridade numérica (`PyTorch` vs. `ONNX`, tolerância `atol=1e-5`) e grava o `model_sha256` no `bot_manifest.json`.

---

### 4.4 Inspeção de Probabilidades, Log de Tomada de Decisão (`DecisionInspector`), Erros e Casos de Borda

#### `DecisionInspector` e `DecisionRecord`
Projetado para auditar a tomada de decisão com base na probabilidade sem comprometer os 60 FPS:
- **Níveis configuráveis:** `Off` (custo quase zero no *hot path*), `Summary` (ação escolhida, probabilidade/confiança, entropia e motivo) e `FullDistribution` (distribuição completa de probabilidades), com filtro opcional por `agent_id` ou intervalo de ticks.
- **Campos do `DecisionRecord`:**
  - Metadados: `tick`, `agent_id`, `backend_used` (`Cpu` / `DirectML`), `latency_us`, `policy_mode` (`Greedy` / `Stochastic(T)`).
  - **Discretas:** `action_mask`, vetor de probabilidades pós-máscara/temperatura (`probs`), `top_k` candidatas com rótulos do manifesto, probabilidade da ação escolhida e **entropia**.
  - **Contínuas:** `mean`, `std`, ação final pós-clamp e `log_prob`.
  - **Motivo (`DecisionReason`):** `GreedyMaxProb`, `SampledByProbability`, `ReusedBetweenDecisionTicks` ou `Fallback(cause)`.
- **Destinos plugáveis:** buffer circular em memória (HUD / inspeção em tempo real), escritor **JSONL** em arquivo e **callback/struct C-ABI** para C++/Unreal.

#### Tratamento de Erros e Casos de Borda
- **`NaN`/`Inf` na observação ou nos logits:** bloqueado antes de afetar o estado do jogo; aciona `default_safe_action` e registra `Fallback(InvalidFloat)` no log.
- **`action_mask` toda zerada (nenhuma ação legal):** evita divisão por zero no *softmax* e retorna `default_safe_action` com `Fallback(AllActionsMasked)`.
- **Falha no backend DirectML (driver/GPU):** faz downgrade automático para a sessão CPU em memória registrando o ocorrido; só falha na inicialização se ambos os backends falharem.
- **Manifesto ou `model_sha256` inválidos:** falha explícita e imediata no carregamento (`BotStatus::InvalidManifest` / `ChecksumMismatch`).
- **Fronteira FFI:** ponteiros nulos, `batch_size == 0` ou buffers insuficientes retornam `BotStatus` explícito sem *UB* nem `panic`.

---

### 4.5 Estratégia de Testes, Benchmarks e Jogos-Exemplo

- **Testes unitários e de contrato (Rust + Python):** carregamento e validação de manifesto/`model_sha256`, estabilidade numérica do *softmax*, *action masking* (inclusive máscara toda zerada), rejeição/fallback em `NaN`/`Inf`, determinismo por `seed`, integridade do `DecisionRecord` e segurança de fronteira na C-ABI.
- **Testes de paridade numérica:** mesmo lote de observações comparado entre `PyTorch`, `Rust CPU` e `Rust DirectML` dentro de tolerância `1e-5`.
- **Integração C/C++ (`examples/c_ffi_demo`):** executável compilado contra `gamebot.h` + biblioteca nativa validando inferência em lote, leitura do log de probabilidades e liberação de recursos.
- **Benchmarks CPU vs. DirectML (`AMD Radeon RX 9060 XT`):** medição de latência para `batch = 1, 16, 64, 128, 512, 1024` bots, calibrando empiricamente o `gpu_batch_threshold` e verificando o orçamento `< 2 ms` para 50–100 bots.
- **2 Jogos-Exemplo de Validação:**
  1. **`arena_2d` (Tempo real, multiagente):** arena 2D com múltiplos bots simultâneos, sensores estruturados (posição relativa, HP, raycasts, cooldowns), ações contínuas/discretas e *action masking* de habilidades. Valida *batching* a 60 FPS, `decision_interval_ticks` e inspeção de probabilidades em tempo real.
  2. **`tactical_turn` (Por turnos, tático em grid):** combate tático em tabuleiro com movimento, ataque e habilidades com alcance/cooldown onde a legalidade das ações muda a cada turno. Valida *action masking* estrito, *self-play* e auditoria jogada a jogada pelo `DecisionInspector`.
  - **Critério objetivo de sucesso:** em ambos os jogos, o bot treinado em Python, exportado para `.onnx` e executado pelo mesmo `BotRuntime` supera consistentemente uma política aleatória válida em avaliação determinística.

---

## 5. Principais Riscos Reconhecidos e Mitigações

| Risco | Impacto | Mitigação |
|-------|---------|-----------|
| **Instalação das toolchains no Windows** (`rustup`, MSVC Build Tools, DLLs do ONNX Runtime + DirectML) | Bloqueio de compilação e execução nativa | Validar `rustc`, `cargo`, compilador C/C++ e carregamento da DLL DirectML como primeira etapa antes do código principal |
| **Crossover CPU vs. DirectML** | Latência pior em GPU para lotes pequenos por overhead de transferência PCIe | Definir `gpu_batch_threshold` por benchmark real na AMD RX 9060 XT (não por estimativa fixa), mantendo CPU como padrão para lotes pequenos |
| **Convergência de RL nos jogos-exemplo** | Demora para validar o ciclo completo se o jogo for complexo demais | Manter `arena_2d` e `tactical_turn` com observações compactas, mecânicas enxutas e *reward shaping* claro para treino rápido |

---

## 6. Rastreabilidade de Skills (`skill-router`)

Skills efetivamente consultadas e aplicadas nesta fase de brainstorming e design:
- `skill-router` — análise inicial do domínio e roteamento de skills.
- `brainstorming` — condução de descoberta, requisitos não funcionais, *Understanding Lock*, exploração de abordagens, validação incremental do design e Decision Log.
- `game-development` — princípios de loop de jogo, orçamento de 60 FPS (< 2 ms para IA) e abstração de ações.
- `ai-agents-architect` — fronteiras explícitas de decisão, rastreabilidade/observabilidade (`DecisionInspector`) e falha explícita/recuperação segura.
- `ml-engineer` e `ai-ml` — interoperabilidade ONNX, paridade treino/inferência e validação de artefatos sem desserialização insegura.
- `python-pro` — padrão Python 3.12 + `uv`, tipagem e testes para o pacote de treinamento.
- `rust-pro` — modularidade em Cargo workspace, segurança na fronteira `unsafe`/C-ABI e validação específica de toolchain/FFI.
