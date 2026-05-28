# 20-Rollout Benchmark Results

Date: 2026-05-28

Policy server: OpenPI `pi0_eval_rbm` with `emb-ai/RoboBenchMart_pi0`

Simulator: RoboBenchMart / ManiSkill headless CPU backend

Safety adapter: `--clip-actions`

Control improvement: `--exec-horizon 10` for the best pi0.5 run

## Contract Check

Before action clipping, `scripts/check_openpi_rbm_contract.py` found:

- observation state dimension: 15
- model norm-stat dimension: 32
- environment action dimension: 13
- policy action chunk shape: `[50, 13]`
- action out-of-bounds ratio: 0.0554
- action dimension 7 out-of-bounds rate: 0.72

This motivated the `--clip-actions` option in `scripts/eval_policy_client.py`.

## Results

### Policy/Execution Ablation on PickToBasket Nivea

| Policy / execution | Episodes | Horizon | Success rate | Any object placed | Non-target moved | Mean server infer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pi0 + clipped actions | 20 | 500 | 10% | 10% | 25% | 81.2 ms |
| pi0.5 + clipped actions | 20 | 600 | 55% | 55% | 10% | 197.1 ms |
| pi0.5 + clipped actions + RHC-10 | 20 | 600 | 75% | 80% | 5% | 86.0 ms |
| pi0.5 + clipped actions + RHC-10 | 20 | 800 | 90% | 90% | 0% | 86.6 ms |

The best setting succeeds on 18/20 rollouts.

### Multi-Task Diagnostics

| Task | Scene split | Episodes | Horizon | Success rate | Any object placed | Non-target moved | Mean action smoothness | Mean server infer |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PickToBasketContNiveaEnv | seen | 20 | 500 | 10% | 10% | 25% | 0.0516 | 81.2 ms |
| PickFromFloorBeansContEnv | seen | 20 | 500 | 20% | 35% | 15% | 0.0420 | 81.2 ms |
| MoveFromBoardToBoardNestleContEnv | seen | 20 | 500 | 0% | 0% | 40% | 0.0442 | 82.2 ms |

## Interpretation

The project result is not framed as a new state-of-the-art policy. Its contribution is an evaluation and diagnosis workflow:

- The original unbounded policy actions produced zero-success smoke tests.
- The contract checker found a concrete action-space mismatch.
- The clipping adapter removed action bound violations.
- pi0.5 plus receding-horizon execution improved PickToBasket Nivea from 55% to 90%.
- Two additional tasks are kept as diagnostic benchmarks rather than hidden.
- The hardest tested task, `MoveFromBoardToBoard`, still failed and showed high non-target displacement, which is useful failure evidence rather than a silent aggregate score.

## Reproduction Commands

```bash
bash bash/eval_pi0_rbm_plus_20traj.sh
```

Each run writes:

```text
metrics.csv
summary.json
failure_report.md
```
