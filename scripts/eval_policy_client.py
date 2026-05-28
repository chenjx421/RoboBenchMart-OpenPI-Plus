import multiprocessing as mp
from functools import partial

import os

from copy import deepcopy
import time
import argparse
import csv
import gymnasium as gym
import numpy as np
from tqdm import tqdm
import os.path as osp
from typing import Optional
from pathlib import Path
import json

from mani_skill.utils.structs.pose import to_sapien_pose
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.trajectory.merge_trajectory import merge_trajectories


import sys
sys.path.append('.')
from dsynth.envs import *
from dsynth.robots import *
from dsynth.web_utils import WebsocketClient


OPEN = 1
CLOSED = -1


def _info_scalar(info, key, default=None):
    if key not in info:
        return default
    value = info[key]
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        value = value[0]
    if hasattr(value, "item"):
        return value.item()
    return value


def _mean_or_none(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _action_smoothness(actions):
    if len(actions) < 2:
        return 0.0
    actions = np.asarray(actions, dtype=np.float32)
    return float(np.linalg.norm(np.diff(actions, axis=0), axis=1).mean())


def _action_bounds_metrics(actions, action_space):
    if not actions:
        return 0.0, 0.0
    actions = np.asarray(actions, dtype=np.float32)
    low = np.asarray(action_space.low, dtype=np.float32)
    high = np.asarray(action_space.high, dtype=np.float32)
    out_of_bounds = (actions < low) | (actions > high)
    return float(np.mean(out_of_bounds)), float(np.max(np.abs(actions)))


def write_metrics(output_dir, rows, output_h5_path, env_id, args):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "metrics.csv"
    fieldnames = [
        "traj_idx",
        "seed",
        "robot_init_pose_seed",
        "success",
        "elapsed_steps",
        "any_obj_placed",
        "any_non_target_displaced",
        "final_robot_static",
        "action_smoothness",
        "action_out_of_bounds_ratio",
        "max_abs_action",
        "mean_policy_infer_ms",
        "mean_server_infer_ms",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    successes = [row["success"] for row in rows]
    lengths = [row["elapsed_steps"] for row in rows]
    summary = {
        "env_id": env_id,
        "scene_dir": args.scene_dir,
        "eval_subdir": args.eval_subdir,
        "num_traj": len(rows),
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "avg_episode_length": float(np.mean(lengths)) if lengths else 0.0,
        "max_episode_length": int(np.max(lengths)) if lengths else 0,
        "successful_seeds": [row["seed"] for row in rows if row["success"]],
        "failed_seeds": [row["seed"] for row in rows if not row["success"]],
        "mean_action_smoothness": _mean_or_none([row["action_smoothness"] for row in rows]),
        "mean_action_out_of_bounds_ratio": _mean_or_none([row["action_out_of_bounds_ratio"] for row in rows]),
        "any_obj_placed_rate": float(np.mean([row["any_obj_placed"] for row in rows])) if rows else 0.0,
        "non_target_displacement_rate": float(np.mean([row["any_non_target_displaced"] for row in rows])) if rows else 0.0,
        "mean_policy_infer_ms": _mean_or_none([row["mean_policy_infer_ms"] for row in rows]),
        "mean_server_infer_ms": _mean_or_none([row["mean_server_infer_ms"] for row in rows]),
        "trajectory_h5": output_h5_path,
        "metrics_csv": str(csv_path),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    report_path = output_dir / "failure_report.md"
    with report_path.open("w") as f:
        f.write("# RoboBenchMart VLA Failure Report\n\n")
        f.write(f"- env_id: `{env_id}`\n")
        f.write(f"- scene_dir: `{args.scene_dir}`\n")
        f.write(f"- episodes: `{len(rows)}`\n")
        f.write(f"- success_rate: `{summary['success_rate']:.3f}`\n")
        f.write(f"- avg_episode_length: `{summary['avg_episode_length']:.1f}`\n")
        f.write(f"- mean_action_smoothness: `{summary['mean_action_smoothness']}`\n")
        f.write(f"- mean_action_out_of_bounds_ratio: `{summary['mean_action_out_of_bounds_ratio']}`\n")
        f.write(f"- any_obj_placed_rate: `{summary['any_obj_placed_rate']:.3f}`\n")
        f.write(f"- non_target_displacement_rate: `{summary['non_target_displacement_rate']:.3f}`\n\n")
        f.write("## Episode Table\n\n")
        f.write("| seed | success | length | obj placed ever | non-target moved | action oob | smoothness |\n")
        f.write("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for row in rows:
            f.write(
                f"| {row['seed']} | {int(row['success'])} | {row['elapsed_steps']} | "
                f"{int(row['any_obj_placed'])} | {int(row['any_non_target_displaced'])} | "
                f"{row['action_out_of_bounds_ratio']:.4f} | {row['action_smoothness']:.4f} |\n"
            )
        f.write("\n## Interpretation\n\n")
        if summary["success_rate"] == 0.0:
            f.write(
                "The rollout did not finish the task under this configuration. "
                "This report is still useful because it separates model-serving correctness, "
                "action-space validity, object-placement progress, collateral object movement, "
                "and inference latency.\n"
            )

    summary["failure_report_md"] = str(report_path)
    return summary


def prepare_obs(obs_raw, language_instruction, time_step):
    left_base_camera_link = obs_raw['sensor_data']['left_base_camera_link']['rgb'][0].cpu().numpy()
    fetch_hand = obs_raw['sensor_data']['fetch_hand']['rgb'][0].cpu().numpy()
    right_base_camera_link = obs_raw['sensor_data']['right_base_camera_link']['rgb'][0].cpu().numpy()
    state = obs_raw['agent']['qpos'][0].cpu().numpy()
    observation = {
        "observation/image": left_base_camera_link,
        "observation/extra_image": right_base_camera_link,
        "observation/wrist_image": fetch_hand,
        "observation/state": state,
        "prompt": language_instruction,
        "time_step": time_step
    }
    return observation


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=str, help=f"Path to scene directory")

    parser.add_argument("-e", "--env-id", type=str, default=None, help=f"Environment to run motion planning solver on.")
    parser.add_argument("--json-path", type=str, default=None, help=f"Path to json file with parameters of the environment. \
                        --env-id is ignored if specified.")

    parser.add_argument("--eval-subdir", type=str, default='octo_pt')
    
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--robot-init-pose-start-seed", type=int, default=None, help="Controls robot init pose randomization. If None, default seed is used")
    
    parser.add_argument("-n", "--num-traj", type=int, default=50, help="Number of trajectories to generate.")
    parser.add_argument("-m", "--max-horizon", type=int, default=500)

    parser.add_argument("-b", "--sim-backend", type=str, default="auto", help="Which simulation backend to use. Can be 'auto', 'cpu', 'gpu'")
    
    parser.add_argument("-r", "--robot-uids", type=str, default="ds_fetch_basket", help=f"Robot id")
    parser.add_argument("--vis", action="store_true", help="whether or not to open a GUI to visualize the solution live")
    parser.add_argument("--save-video", action="store_true", help="whether or not to save videos locally")
    parser.add_argument("--save-traj", action="store_true", help="whether or not to save trajectory locally")
    parser.add_argument("--clip-actions", action="store_true", help="clip policy actions to the environment action space")
    parser.add_argument(
        "--exec-horizon",
        type=int,
        default=None,
        help="number of actions to execute from each predicted action chunk before re-querying the policy",
    )
    parser.add_argument("--traj-name", type=str, help="The name of the trajectory .h5 file that will be created.")
    parser.add_argument("--shader", default="default", type=str, help="Change shader used for rendering. Default is 'default' which is very fast. Can also be 'rt' for ray tracing and generating photo-realistic renders. Can also be 'rt-fast' for a faster but lower quality ray-traced renderer")
     
    parser.add_argument("--host", type=str, default='localhost')
    parser.add_argument("--port", type=int, default=8000)
    
    return parser.parse_args()

def main(args) -> str:
    scene_dir = args.scene_dir
    record_dir = args.scene_dir + '/evaluations'

    json_path = args.json_path
    if json_path is not None:
        with open(str(json_path), 'r') as f:
            scenes_data = json.load(f)

    env_id = scenes_data['env_info']['env_id'] if json_path is not None else args.env_id
    robot_uids=scenes_data['env_info']['env_kwargs']['robot_uids'] if json_path is not None else args.robot_uids
    control_mode=scenes_data['env_info']['env_kwargs']['control_mode'] if json_path is not None else 'pd_joint_pos'
    viewer_camera_configs=scenes_data['env_info']['env_kwargs']['viewer_camera_configs'] if json_path is not None else {'shader_pack': args.shader}
    human_render_camera_configs=scenes_data['env_info']['env_kwargs']['human_render_camera_configs'] if json_path is not None else {'shader_pack': args.shader}
    sensor_configs=scenes_data['env_info']['env_kwargs']['sensor_configs'] if json_path is not None else None
    render_mode=scenes_data['env_info']['env_kwargs']['render_mode'] if json_path is not None else 'rgb_array'
    enable_shadow=scenes_data['env_info']['env_kwargs']['enable_shadow'] if json_path is not None else True
    obs_mode='rgb' #scenes_data['env_info']['env_kwargs']['obs_mode'] if json_path is not None else 'rgb'
    
    if json_path is None and args.env_id is None:
        raise AttributeError("Either --env-id or --json-path must be specified")

    env = gym.make(env_id, 
                    robot_uids=robot_uids,
                    config_dir_path = scene_dir,
                    num_envs=1, 
                    control_mode=control_mode,
                    viewer_camera_configs=viewer_camera_configs, 
                    human_render_camera_configs=human_render_camera_configs,
                    sensor_configs=sensor_configs,
                    sim_backend=args.sim_backend,
                    render_mode=render_mode, 
                    enable_shadow=enable_shadow,
                    obs_mode=obs_mode,
                    parallel_in_single_scene = False,
                    )
    
    if not args.traj_name:
        new_traj_name = time.strftime("%Y%m%d_%H%M%S")
    else:
        new_traj_name = args.traj_name

    env = RecordEpisode(
        env,
        output_dir=osp.join(record_dir, args.eval_subdir),
        trajectory_name=new_traj_name, save_video=args.save_video,
        source_type="Policy",
        source_desc="Policy evaluation",
        video_fps=30,
        record_reward=False,
        save_on_reset=False
    )

    output_h5_path = env._h5_file.filename
    
    print(f"Octo evaluation on {env_id}")

    client = WebsocketClient(host=args.host, port=args.port)

    pbar = tqdm(range(args.num_traj))
    successes = []
    solution_episode_lengths = []

    seed = args.start_seed - 1

    init_pose_seed = args.robot_init_pose_start_seed
    if init_pose_seed is not None:
        init_pose_seed -= 1

    reset_options={'reconfigure': True}

    successfull_episodes = []
    episode_rows = []
    metrics_output_dir = osp.join(record_dir, args.eval_subdir)

    for traj_idx in range(args.num_traj):
        if json_path is not None:
            seed = scenes_data['episodes'][traj_idx]['episode_seed']
        else:
            seed += 1

        if init_pose_seed is not None:
            init_pose_seed += 1
            reset_options['robot_init_pose_seed'] = init_pose_seed

        obs, info = env.reset(seed=seed, options=reset_options)
        language_instruction = env.language_instructions[0]

        i = 0
        episode_actions = []
        policy_infer_ms = []
        server_infer_ms = []
        any_obj_placed = False
        any_non_target_displaced = False
        final_robot_static = None
        # for i in range(args.max_horizon):
        while True:
            # obs['timestep_pad_mask'] = obs['timestep_pad_mask'].astype(np.bool_)
            obs_prepared = prepare_obs(obs, language_instruction, i)
            response = client.infer(obs_prepared)
            actions = response["actions"]
            if args.exec_horizon is not None:
                actions = actions[: args.exec_horizon]
            policy_infer_ms.append(response.get("policy_timing", {}).get("infer_ms"))
            server_infer_ms.append(response.get("server_timing", {}).get("infer_ms"))

            for action in actions:
                action = action.astype(np.float32)
                action[8] = 0
                action[9] = 0
                if args.clip_actions:
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                episode_actions.append(action.copy())
                obs, reward, done, trunc, info = env.step(action)
                any_obj_placed = any_obj_placed or bool(_info_scalar(info, "is_obj_placed", False))
                any_non_target_displaced = any_non_target_displaced or bool(
                    _info_scalar(info, "is_non_target_produncts_displaced", False)
                )
                final_robot_static = _info_scalar(info, "is_robot_static", None)
                i += 1
                if done or trunc or i >= args.max_horizon:
                    break

            if args.vis:
                env.render()

            if done or trunc:
                break

            if i >= args.max_horizon:
                break
        
        success = info["success"][0].item()
        if success:
            successfull_episodes.append(seed)
        elapsed_steps = info["elapsed_steps"][0].item()
        solution_episode_lengths.append(elapsed_steps)

        successes.append(success)
        action_oob_ratio, max_abs_action = _action_bounds_metrics(episode_actions, env.action_space)
        episode_rows.append(
            {
                "traj_idx": traj_idx,
                "seed": seed,
                "robot_init_pose_seed": init_pose_seed,
                "success": bool(success),
                "elapsed_steps": int(elapsed_steps),
                "any_obj_placed": bool(any_obj_placed),
                "any_non_target_displaced": bool(any_non_target_displaced),
                "final_robot_static": bool(final_robot_static) if final_robot_static is not None else None,
                "action_smoothness": _action_smoothness(episode_actions),
                "action_out_of_bounds_ratio": action_oob_ratio,
                "max_abs_action": max_abs_action,
                "mean_policy_infer_ms": _mean_or_none(policy_infer_ms),
                "mean_server_infer_ms": _mean_or_none(server_infer_ms),
            }
        )

        if args.save_traj:
            env.flush_trajectory()

        if args.save_video:
            env.flush_video(str(seed))
        pbar.update(1)
        pbar.set_postfix(
            dict(
                success_rate=np.mean(successes),
                avg_episode_length=np.mean(solution_episode_lengths),
                max_episode_length=np.max(solution_episode_lengths),
                # min_episode_length=np.min(solution_episode_lengths)
            )
        )

    summary = write_metrics(metrics_output_dir, episode_rows, output_h5_path, env_id, args)
    print("Results:", successfull_episodes, len(successfull_episodes),  len(successfull_episodes)/len(successes))
    print("Summary:", json.dumps(summary, indent=2))
    env.close()
    return output_h5_path

if __name__ == "__main__":
    # start = time.time()
    mp.set_start_method("spawn")
    main(parse_args())
    # print(f"Total time taken: {time.time() - start}")
