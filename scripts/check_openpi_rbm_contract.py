import argparse
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

sys.path.append(".")
from dsynth.envs import *  # noqa: F403
from dsynth.robots import *  # noqa: F403
from dsynth.web_utils import WebsocketClient
from scripts.eval_policy_client import prepare_obs


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _load_norm_stats(path):
    with open(path) as f:
        stats = json.load(f)
    return stats.get("norm_stats", stats)


def _array_summary(array):
    array = np.asarray(array)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean_abs": float(np.mean(np.abs(array))),
    }


def _bounds_report(actions, action_space):
    actions = np.asarray(actions, dtype=np.float32)
    low = np.asarray(action_space.low, dtype=np.float32)
    high = np.asarray(action_space.high, dtype=np.float32)
    below = actions < low
    above = actions > high
    violations = below | above
    return {
        "action_space_low": low.tolist(),
        "action_space_high": high.tolist(),
        "out_of_bounds_ratio": float(np.mean(violations)),
        "out_of_bounds_by_dim": np.mean(violations, axis=0).tolist(),
        "min_margin_to_low": np.min(actions - low, axis=0).tolist(),
        "min_margin_to_high": np.min(high - actions, axis=0).tolist(),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--env-id", default="PickToBasketContNiveaEnv")
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--json-path", default=None)
    parser.add_argument("--robot-uids", default="ds_fetch_basket")
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--norm-stats", default="models/pi0/assets/rbm_dataset/norm_stats.json")
    parser.add_argument("--output-dir", default="diagnostics/openpi_rbm_contract")
    return parser.parse_args()


def main():
    args = parse_args()
    scenes_data = None
    if args.json_path:
        with open(args.json_path) as f:
            scenes_data = json.load(f)

    env_id = scenes_data["env_info"]["env_id"] if scenes_data else args.env_id
    robot_uids = scenes_data["env_info"]["env_kwargs"]["robot_uids"] if scenes_data else args.robot_uids
    control_mode = scenes_data["env_info"]["env_kwargs"]["control_mode"] if scenes_data else "pd_joint_pos"
    viewer_camera_configs = scenes_data["env_info"]["env_kwargs"]["viewer_camera_configs"] if scenes_data else {}
    human_render_camera_configs = scenes_data["env_info"]["env_kwargs"]["human_render_camera_configs"] if scenes_data else {}
    sensor_configs = scenes_data["env_info"]["env_kwargs"]["sensor_configs"] if scenes_data else None
    render_mode = scenes_data["env_info"]["env_kwargs"]["render_mode"] if scenes_data else "rgb_array"
    enable_shadow = scenes_data["env_info"]["env_kwargs"]["enable_shadow"] if scenes_data else True

    env = gym.make(
        env_id,
        robot_uids=robot_uids,
        config_dir_path=args.scene_dir,
        num_envs=1,
        control_mode=control_mode,
        viewer_camera_configs=viewer_camera_configs,
        human_render_camera_configs=human_render_camera_configs,
        sensor_configs=sensor_configs,
        sim_backend=args.sim_backend,
        render_mode=render_mode,
        enable_shadow=enable_shadow,
        obs_mode="rgb",
        parallel_in_single_scene=False,
    )

    seed = scenes_data["episodes"][0]["episode_seed"] if scenes_data else 0
    obs, info = env.reset(seed=seed, options={"reconfigure": True})
    prompt = env.language_instructions[0]
    prepared = prepare_obs(obs, prompt, 0)

    client = WebsocketClient(host=args.host, port=args.port)
    response = client.infer(prepared)
    actions = np.asarray(response["actions"])
    norm_stats = _load_norm_stats(args.norm_stats)

    report = {
        "env_id": env_id,
        "scene_dir": args.scene_dir,
        "seed": seed,
        "prompt": prompt,
        "control_mode": control_mode,
        "observation": {
            key: _array_summary(value)
            for key, value in prepared.items()
            if key.startswith("observation/")
        },
        "norm_stats_dims": {
            "state": len(norm_stats["state"]["mean"]),
            "actions": len(norm_stats["actions"]["mean"]),
        },
        "state_nonzero_dim": int(np.asarray(prepared["observation/state"]).shape[0]),
        "action_output": _array_summary(actions),
        "action_output_shape": list(actions.shape),
        "action_space_shape": list(env.action_space.shape),
        "bounds": _bounds_report(actions, env.action_space),
        "policy_timing": response.get("policy_timing", {}),
        "server_timing": response.get("server_timing", {}),
        "notes": [
            "RoboBenchMart Fetch observations use 15-D qpos state and 13-D control actions.",
            "The OpenPI model internally pads state/actions to 32 dimensions using normalization stats.",
            "eval_policy_client.py freezes action dimensions 8 and 9 to keep selected body joints fixed.",
        ],
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "contract_report.json"
    md_path = output_dir / "contract_report.md"
    with json_path.open("w") as f:
        json.dump(report, f, indent=2, default=_jsonable)

    with md_path.open("w") as f:
        f.write("# OpenPI RoboBenchMart Contract Report\n\n")
        f.write(f"- env_id: `{env_id}`\n")
        f.write(f"- prompt: `{prompt}`\n")
        f.write(f"- state_dim: `{report['state_nonzero_dim']}` / norm stats `{report['norm_stats_dims']['state']}`\n")
        f.write(f"- action_shape: `{report['action_output_shape']}` / env action space `{report['action_space_shape']}`\n")
        f.write(f"- out_of_bounds_ratio: `{report['bounds']['out_of_bounds_ratio']:.4f}`\n")
        f.write(f"- server_infer_ms: `{report['server_timing'].get('infer_ms')}`\n\n")
        f.write("## Observation Keys\n\n")
        for key, value in report["observation"].items():
            f.write(f"- `{key}`: shape={value['shape']}, dtype={value['dtype']}\n")
        f.write("\n## Notes\n\n")
        for note in report["notes"]:
            f.write(f"- {note}\n")

    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
