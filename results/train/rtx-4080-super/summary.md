# Training runs

Accuracy: GSM8K test, greedy, MetaMathQA prompt. Loss: mean over the last 10% of steps. Speed: median of the logged windows after the first 10% of steps.

| model | method | select | density | lr | seed | examples | steps | loss | GSM8K % | ms/step | target tok/s | peak GB | trained params | run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | masked | random | 0.05 | 0.0001 | 0 | 19280 | 200 | 0.1566 |  | 1572.8 | 3359.7 | 10.81 | 65142784 | 20261218-023311-masked-random-d0.05-lr0.0001-s0-check |
| Qwen2.5-1.5B | sparse | random | 0.05 | 0.0001 | 0 | 19280 | 200 | 0.1566 |  | 1196.9 | 4443.7 | 8.48 | 65142784 | 20261218-023856-sparse-random-d0.05-lr0.0001-s0-check |
| Qwen2.5-1.5B | masked | random | 0.05 | 0.0001 | 0 | 19280 | 200 | 0.1564 |  | 1572.5 | 3360.3 | 10.81 | 65142784 | 20261218-024322-masked-random-d0.05-lr0.0001-s0-check |
| Qwen2.5-1.5B | sparse | random | 0.05 | 0.0001 | 0 | 19280 | 200 | 0.1566 |  | 1187.7 | 4444.9 | 8.48 | 65142784 | 20261218-024853-sparse-random-d0.05-lr0.0001-s0-check |
| Qwen2.5-1.5B | none |  |  |  |  | 0 |  |  | 58.0 |  |  |  |  | 20261218-025306-none |
| Qwen2.5-1.5B | lora r16 |  |  | 0.0002 | 0 | 19280 | 602 | 0.1534 | 70.43 | 1970.8 | 2677.3 | 7.89 | 18464768 | 20261218-025650-lora-r16-lr0.0002-s0 |
| Qwen2.5-1.5B | sparse | random | 0.05 | 0.0001 | 0 | 19280 | 602 | 0.154 | 69.52 | 1182.6 | 4427.9 | 8.48 | 65142784 | 20261218-032103-sparse-random-d0.05-lr0.0001-s0 |
| Qwen2.5-1.5B | sparse | grad | 0.05 | 0.0001 | 0 | 19280 | 602 | 0.1548 | 70.05 | 1178.6 | 4461.5 | 8.53 | 65142784 | 20261218-033533-sparse-grad-d0.05-lr0.0001-s0 |
| Qwen2.5-1.5B | sparse | wanda | 0.05 | 0.0001 | 0 | 19280 | 602 | 0.1548 | 68.76 | 1175.4 | 4451.3 | 8.48 | 65142784 | 20261218-035022-sparse-wanda-d0.05-lr0.0001-s0 |
| Qwen2.5-1.5B | sparse | grad | 0.05 | 3e-05 | 0 | 19280 | 602 | 0.1539 | 69.22 | 1176.5 | 4453.9 | 8.53 | 65142784 | 20261218-040507-sparse-grad-d0.05-lr3e-05-s0 |
| Qwen2.5-1.5B | sparse | grad | 0.05 | 0.0003 | 0 | 19280 | 602 | 0.1624 | 67.63 | 1179.7 | 4448.7 | 8.53 | 65142784 | 20261218-041925-sparse-grad-d0.05-lr0.0003-s0 |

## Correctness: sparse (tile dW kernels) against masked (dense dW), same tiles and seed

| model | check | steps | max abs loss diff | max rel | mean abs | final sparse | final masked |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | check | 200 | 0.0015 | 0.86% | 0.0003 | 0.1566 | 0.1564 |
