# Game Bot RL SDK

SDK genérico de **BOT baseado em Machine Learning / Reinforcement Learning** para jogos, composto por um **pipeline de treinamento em Python (PyTorch)** e um **runtime nativo de inferência embarcada em Rust com ONNX Runtime (CPU e GPU DirectML)** e **interface C-ABI (`bot-ffi`)**.

## Arquitetura do Workspace

### Crates Rust (`crates/`)
- `crates/bot-core` — Contratos agnósticos de observação, espaços de ação (discreto, multi-discreto, contínuo e híbrido), *action masking* e log estruturado de decisões.
- `crates/bot-runtime-ort` — Runtime embarcado de inferência com `ort` (ONNX Runtime 1.24.4), execução em lote (*batching*), fallback automático GPU DirectML → CPU e validação SHA-256 de manifesto/modelo.
- `crates/bot-ffi` — Fronteira C-ABI segura (`catch_unwind`, `BotStatus`, fallback seguro) para integração com motores em C/C++.
- `crates/bot-bridge` — Ponte binária entre ambientes nativos e o loop de treinamento em Python.

### Treinamento em Python (`python/`)
- `python/gamebot_train` — Pipeline de treinamento RL (PyTorch) e exportação declarativa para ONNX + `bot_manifest.json`.
- `python/tests` — Testes automatizados do pacote de treinamento.

### Exemplos e Benchmarks (`examples/`)
- `examples/arena_2d` — Jogo-exemplo em tempo real multiagente.
- `examples/tactical_turn` — Jogo-exemplo por turnos com *action masking* dinâmico.
- `examples/c_ffi_demo` — Consumidor mínimo em C/C++ via FFI.
- `examples/hades_bench` — Bridge C++17 e GUI interativa Win32.
- `examples/cs2_bench` — Cenário tático, bots, GUI e scripts de treinamento.
- `examples/bench_inference` — Benchmark de latência CPU vs. DirectML.

## Documentação

- [Especificação de Design](docs/design.md)
- [Benchmarks de Inferência (CPU vs. DirectML)](docs/benchmarks.md)
