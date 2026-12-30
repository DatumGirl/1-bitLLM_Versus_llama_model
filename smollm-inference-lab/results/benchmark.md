# SmolLM2 CPU benchmark

Measured on AMD EPYC 9V74 80-Core Processor with 4 inference threads. Each performance request generated 24 tokens.

| Weights | Clients | Requests | Aggregate output tok/s | Median server decode tok/s | Median first text (ms) | P95 first text (ms) | P95 completion (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 1 | 64 | 11.82 | 37.91 | 141.9 | 841.2 | 9316.8 |
| FP16 | 4 | 64 | 36.21 | 20.30 | 509.6 | 2451.8 | 13749.5 |
| Q4_0 | 1 | 64 | 18.62 | 52.64 | 88.9 | 422.3 | 3798.1 |
| Q4_0 | 4 | 64 | 36.46 | 32.31 | 222.9 | 1738.4 | 9391.0 |

| Weights | GGUF size (MiB) | Exact matches |
|---|---:|---:|
| FP16 | 258.34 | 1/16 |
| Q4_0 | 73.98 | 1/16 |

## Throughput in execution order

Each row is one measured wall-clock window. Compare the repeats to see run-to-run variation.

| Round | Weights | Clients | Elapsed (s) | Output tokens/s |
|---:|---|---:|---:|---:|
| 1 | FP16 | 1 | 110.63 | 6.94 |
| 1 | FP16 | 4 | 31.44 | 24.43 |
| 1 | Q4_0 | 1 | 41.04 | 18.71 |
| 1 | Q4_0 | 4 | 29.11 | 26.39 |
| 2 | Q4_0 | 4 | 13.02 | 58.98 |
| 2 | Q4_0 | 1 | 41.46 | 18.53 |
| 2 | FP16 | 4 | 10.99 | 69.89 |
| 2 | FP16 | 1 | 19.29 | 39.81 |

## Paired short answers

Each row shows one greedy completion for the same question. A check mark indicates an exact match after normalization.

| Case | Accepted answer | FP16 output | Q4_0 output |
|---|---|---|---|
| ticket | INC-482 | ✗ The incident ticket is INC-482 and the owner is Uma. | ✗ The ticket ID is 123. |
| region | west | ✗ The region is "west." | ✗ The region is West. |
| port | 8080 | ✗ The server listens on port 8080 and uses four workers. | ✗ The server listens on port 8080 and uses four workers. |
| owner | blue | ✗ Team Blue owns Billing. | ✗ Team Blue owns Billing. |
| sum | 12 | ✗ 7 + 5 = 12. | ✗ 7 + 5 = 12 |
| multiply | 12 | ✗ There are 3 * 4 = 12 items in total. | ✗ In total, there are 3 * 4 = 12 items. |
| subtract | 8 | ✗ The queue starts with 15 jobs. Seven finish. Therefore, the queue has 15 + 7 = | ✗ 7 - 15 - 1 - 1 - 1 - 1 - 1 - 1 - |
| half | 9 | ✗ Half of 18 is 12. | ✗ Half of 18 equals 12. |
| capital | Paris | ✗ The capital city of France is Paris. | ✗ The capital city of France is Paris. |
| planet | Mars | ✗ The Red Planet is called Mars. | ✗ Red Planet |
| weekday | Tuesday | ✗ One word. | ✗ One word. |
| opposite | south | ✗ The opposite of north on a compass is the direction of the south pole. | ✗ The opposite of north on a compass is the opposite of the direction of the magnetic north. |
| threshold | yes | ✓ Yes. | ✓ Yes. |
| sort | 4 | ✗ The smallest number is 19. | ✗ 19, 4, 23, 8. |
| sequence | validate | ✗ The second step is "validate" or "verify". | ✗ The second step is "validate." |
| status | open | ✗ The ticket is unresolved. | ✗ The ticket is unresolved. |
