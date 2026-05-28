#!/usr/bin/env bash
set -euo pipefail

python scripts/eval_policy_client.py \
  --scene-dir demo_envs/pick_to_basket \
  --json-path demo_envs/pick_to_basket/demos/motionplanning/pick_to_basket_nivea_248traj_4workers.json \
  --eval-subdir pi0_rbm_plus_seen_nivea_20traj_clip \
  --max-horizon 500 \
  --num-traj 20 \
  --sim-backend cpu \
  --clip-actions

python scripts/eval_policy_client.py \
  --scene-dir demo_envs/pick_from_floor \
  --json-path demo_envs/pick_from_floor/demos/motionplanning/pick_from_floor_beans_248traj_4workers.json \
  --eval-subdir pi0_rbm_plus_seen_floor_beans_20traj_clip \
  --max-horizon 500 \
  --num-traj 20 \
  --sim-backend cpu \
  --clip-actions

python scripts/eval_policy_client.py \
  --scene-dir demo_envs/move_from_board_to_board_nestle \
  --json-path demo_envs/move_from_board_to_board_nestle/demos/motionplanning/move_from_board_to_board_nestle_248traj_4workers.json \
  --eval-subdir pi0_rbm_plus_seen_board_nestle_20traj_clip \
  --max-horizon 500 \
  --num-traj 20 \
  --sim-backend cpu \
  --clip-actions
