# Benchmarks de Inferência — CPU vs. DirectML (AMD Radeon RX 9060 XT)

> **Ambiente medido:** Windows (x86_64), GPU **AMD Radeon RX 9060 XT**, ONNX Runtime `1.24.4` (`ort 2.0.0-rc.15`, `load-dynamic` + `DirectML`), build `--release`, `20` iterações de *warmup* + `200` iterações medidas por ponto via `examples/bench_inference`.

---

## 1. Política Compacta (`arena_2d`: `obs_dim=16`, MLP `64×64`, saída Hybrid)

| Provider | Batch | Mean (µs) | p50 (µs) | p95 (µs) |
|---|---:|---:|---:|---:|
| CPU (1 thread) | 1 | 17.4 | 17.2 | 17.8 |
| CPU (1 thread) | 16 | 21.9 | 20.9 | 26.6 |
| CPU (1 thread) | 64 | 32.2 | 31.7 | 34.4 |
| CPU (1 thread) | 128 | 48.5 | 46.4 | 60.8 |
| CPU (1 thread) | 512 | 148.0 | 132.4 | 218.8 |
| CPU (1 thread) | 1024 | 278.8 | 247.6 | 391.6 |
| CPU (4 threads) | 1 | 18.6 | 17.3 | 25.2 |
| CPU (4 threads) | 16 | 24.7 | 21.8 | 41.1 |
| CPU (4 threads) | 64 | 33.2 | 31.2 | 45.1 |
| CPU (4 threads) | 128 | 46.9 | 42.5 | 75.1 |
| CPU (4 threads) | 512 | 110.6 | 103.0 | 162.7 |
| CPU (4 threads) | 1024 | 203.6 | 180.9 | 258.8 |
| DirectML (RX 9060 XT) | 1 | 267.8 | 237.6 | 378.3 |
| DirectML (RX 9060 XT) | 16 | 1200.5 | 1165.7 | 1416.2 |
| DirectML (RX 9060 XT) | 64 | 1142.2 | 1091.5 | 1394.2 |
| DirectML (RX 9060 XT) | 128 | 1102.4 | 1032.6 | 1434.4 |
| DirectML (RX 9060 XT) | 512 | 1107.8 | 1046.4 | 1464.5 |
| DirectML (RX 9060 XT) | 1024 | 1141.1 | 1071.6 | 1448.2 |

---

## 2. Política Mais Densa (`stress_256`: `obs_dim=32`, MLP `256×256`, `Discrete(12)`)

| Provider | Batch | Mean (µs) | p50 (µs) | p95 (µs) |
|---|---:|---:|---:|---:|
| CPU (1 thread) | 1 | 14.3 | 13.8 | 16.3 |
| CPU (1 thread) | 16 | 34.0 | 33.4 | 38.1 |
| CPU (1 thread) | 64 | 105.5 | 103.3 | 116.1 |
| CPU (1 thread) | 128 | 202.0 | 197.7 | 220.0 |
| CPU (1 thread) | 512 | 847.3 | 765.9 | 1110.6 |
| CPU (1 thread) | 1024 | 1536.4 | 1515.1 | 1657.1 |
| CPU (4 threads) | 1 | 15.5 | 12.9 | 24.7 |
| CPU (4 threads) | 16 | 39.5 | 39.1 | 43.2 |
| CPU (4 threads) | 64 | 65.9 | 60.4 | 91.2 |
| CPU (4 threads) | 128 | 121.4 | 106.3 | 180.9 |
| CPU (4 threads) | 512 | 307.6 | 293.9 | 347.7 |
| CPU (4 threads) | 1024 | 692.5 | 610.4 | 964.9 |
| DirectML (RX 9060 XT) | 1 | 199.2 | 186.2 | 253.3 |
| DirectML (RX 9060 XT) | 16 | 874.1 | 852.5 | 1010.2 |
| DirectML (RX 9060 XT) | 64 | 913.0 | 870.2 | 1184.0 |
| DirectML (RX 9060 XT) | 128 | 925.2 | 881.7 | 1187.6 |
| DirectML (RX 9060 XT) | 512 | 932.5 | 896.9 | 1192.7 |
| DirectML (RX 9060 XT) | 1024 | 1027.7 | 984.7 | 1343.2 |

---

## 3. Análise e Calibração de `gpu_batch_threshold`

- **Orçamento de 60 FPS (< 2.000 µs para 50–100 bots):** amplamente atendido. Em `batch = 64`, a latência p50 em CPU foi de **31,7 µs** (`0,032 ms`) na política `64×64` e **103,3 µs** (`0,103 ms`) na política `256×256` (1 thread).
- **Comportamento do DirectML na RX 9060 XT:** possui um piso de despacho quase constante (~`0,85–1,17 ms` entre `batch = 16` e `1024`), absorvendo o aumento de lote com crescimento mínimo de tempo.
- **Ponto de cruzamento (*crossover*):**
  - Em redes compactas (`64×64`), a CPU permanece mais rápida até `batch = 1024` (`181–248 µs` vs. `1072 µs` DirectML).
  - Em redes maiores (`256×256`), o DirectML (`p50 = 984,7 µs`) já supera a CPU *single-thread* (`p50 = 1515,1 µs`) antes de `batch = 1024` (cruzamento estimado entre `512` e `1024` bots).
- **Recomendação prática para `OrtConfig`:** manter `CPU` como padrão para lotes de 1 a ~512 bots em redes compactas (economiza CPU/GPU e evita *overhead* de cópia), configurando `gpu_batch_threshold = 768..1024` (ou menor em redes maiores/multi-camada) quando houver alta densidade de agentes ou liberação intencional de núcleos de CPU para física/renderização do jogo.
