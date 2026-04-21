#!/usr/bin/env python3

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import isaacgym  # noqa: F401 - required before gym imports
from isaacgym import gymapi
from isaacgym.torch_utils import quat_rotate_inverse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403 - registers tasks
from legged_gym.envs.base.humanoid_char import convert_to_global_root_body_pos
from legged_gym.envs.base.legged_robot import euler_from_quaternion
from legged_gym.gym_utils.helpers import class_to_dict, parse_sim_params, set_seed
from legged_gym.gym_utils.task_registry import task_registry


DEFAULT_SELECTED_JSON = (
    "/data/shared_folder/GMR/outputs/picture/"
    "tienkung_ei_accad_train20260329_120924/selected_motions.json"
)
DEFAULT_MOTION_CONFIG = (
    f"{LEGGED_GYM_ROOT_DIR}/motion_data_configs/paper_tienkung4.yaml"
)
DEFAULT_SAVE_DIR = (
    "/data/shared_folder/GMR/outputs/picture/"
    "tienkung_ei_accad_train20260329_120924/tienkung_stu_future_eval"
)
ROLL_PITCH_STABLE_DEG = 20.0
EPS = 1e-8


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paper-oriented tracking evaluation for TWIST2 future policies."
    )
    parser.add_argument("--task", type=str, default="tienkung_stu_future")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--motion-config", type=str, default=DEFAULT_MOTION_CONFIG)
    parser.add_argument("--selected-json", type=str, default=DEFAULT_SELECTED_JSON)
    parser.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-start-phases", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--plot-dpi", type=int, default=180)
    return parser.parse_args()


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def rad_to_deg(value):
    return float(np.rad2deg(value))


def tensor_first_float(value):
    if torch.is_tensor(value):
        return float(value.reshape(-1)[0].item())
    return float(value)


def load_selected_motions(selected_json_path):
    with open(selected_json_path, "r", encoding="utf-8") as f:
        motions = json.load(f)

    if not isinstance(motions, list) or len(motions) == 0:
        raise ValueError(f"selected_motions.json must contain a non-empty list: {selected_json_path}")

    required_keys = {"motion_id", "title_cn", "title_en", "relative_pkl_path", "pkl_path"}
    for motion in motions:
        missing = required_keys - set(motion.keys())
        if missing:
            raise ValueError(f"Selected motion entry missing keys {sorted(missing)}: {motion}")

    return motions


def infer_motion_root(selected_motions):
    first = selected_motions[0]
    full = Path(first["pkl_path"]).resolve()
    relative = Path(first["relative_pkl_path"])
    if len(relative.parts) == 0:
        raise ValueError(f"Invalid relative_pkl_path: {relative}")
    return str(full.parents[len(relative.parts) - 1])


def write_motion_config_if_needed(motion_config_path, selected_motions):
    root_path = infer_motion_root(selected_motions)
    expected_files = [motion["relative_pkl_path"] for motion in selected_motions]

    path = Path(motion_config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        existing_root = cfg.get("root_path")
        existing_files = [entry.get("file") for entry in cfg.get("motions", [])]
        if existing_root != root_path or existing_files != expected_files:
            raise ValueError(
                "Motion config does not match selected_motions.json exactly. "
                f"Expected root_path={root_path}, files={expected_files}, "
                f"got root_path={existing_root}, files={existing_files}"
            )
        return

    ensure_dir(path.parent)
    cfg = {
        "root_path": root_path,
        "motions": [{"file": relative_path, "weight": 1.0} for relative_path in expected_files],
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


def build_env(task_name, motion_file, sim_device, seed):
    env_cfg, _ = task_registry.get_cfgs(task_name)
    env_cfg = copy.deepcopy(env_cfg)

    env_cfg.seed = seed
    env_cfg.env.num_envs = 1
    env_cfg.env.rand_reset = False
    env_cfg.env.record_video = False
    env_cfg.env.episode_length_s = max(float(env_cfg.env.episode_length_s), 300.0)
    if hasattr(env_cfg.env, "randomize_start_pos"):
        env_cfg.env.randomize_start_pos = False
    if hasattr(env_cfg.env, "randomize_start_yaw"):
        env_cfg.env.randomize_start_yaw = False
    if hasattr(env_cfg.env, "evaluation_mode"):
        env_cfg.env.evaluation_mode = False
    if hasattr(env_cfg.env, "force_full_masking"):
        env_cfg.env.force_full_masking = False

    env_cfg.motion.motion_file = motion_file
    env_cfg.motion.motion_curriculum = False
    if hasattr(env_cfg.motion, "use_error_aware_sampling"):
        env_cfg.motion.use_error_aware_sampling = False
    if hasattr(env_cfg.motion, "motion_dr_enabled"):
        env_cfg.motion.motion_dr_enabled = False

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.domain_rand_general = False
    env_cfg.domain_rand.randomize_gravity = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.push_robots = False
    if hasattr(env_cfg.domain_rand, "push_end_effector"):
        env_cfg.domain_rand.push_end_effector = False
    if hasattr(env_cfg.domain_rand, "randomize_motor"):
        env_cfg.domain_rand.randomize_motor = False
    env_cfg.domain_rand.action_delay = False

    use_gpu = sim_device.startswith("cuda")
    sim_args = SimpleNamespace(
        physics_engine=gymapi.SIM_PHYSX,
        use_gpu=use_gpu,
        subscenes=0,
        use_gpu_pipeline=use_gpu,
        num_threads=0,
        device=sim_device,
    )

    set_seed(seed)
    sim_params = parse_sim_params(sim_args, {"sim": class_to_dict(env_cfg.sim)})
    task_class = task_registry.get_task_class(task_name)
    env = task_class(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=gymapi.SIM_PHYSX,
        sim_device=sim_device,
        headless=True,
    )
    return env


def build_policy_runner(env, task_name, checkpoint_path, rl_device):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

    _, train_cfg = task_registry.get_cfgs(task_name)
    train_cfg = copy.deepcopy(train_cfg)
    train_cfg.runner.resume = False

    runner_args = SimpleNamespace(
        seed=None,
        max_iterations=None,
        resume=False,
        experiment_name=None,
        run_name=None,
        load_run=None,
        checkpoint=None,
        fix_action_std=False,
        no_rand=False,
        teacher_exptid=None,
        teacher_checkpoint=-1,
        eval_student=True,
        config_overrides={},
        rl_device=rl_device,
        resumeid=None,
        proj_name=None,
        num_envs=None,
        rows=None,
        cols=None,
        record_video=False,
        teleop_mode=False,
    )

    runner, _ = task_registry.make_alg_runner(
        log_root=None,
        env=env,
        name=task_name,
        args=runner_args,
        train_cfg=train_cfg,
    )
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=env.device)

    normalizer = None
    if env.cfg.env.normalize_obs:
        try:
            normalizer = runner.get_normalizer(device=env.device)
        except Exception:
            normalizer = None

    return policy, normalizer


def refresh_sim_tensors(env):
    env.gym.refresh_actor_root_state_tensor(env.sim)
    env.gym.refresh_dof_state_tensor(env.sim)
    env.gym.refresh_net_contact_force_tensor(env.sim)
    env.gym.refresh_rigid_body_state_tensor(env.sim)
    env.gym.refresh_force_sensor_tensor(env.sim)
    env.base_quat[:] = env.root_states[:, 3:7]
    env.base_lin_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 7:10])
    env.base_ang_vel[:] = quat_rotate_inverse(env.base_quat, env.root_states[:, 10:13])
    env.projected_gravity[:] = quat_rotate_inverse(env.base_quat, env.gravity_vec)
    env.roll, env.pitch, env.yaw = euler_from_quaternion(env.base_quat)


def zero_eval_buffers(env, env_ids):
    env.last_actions[env_ids] = 0.0
    env.last_dof_vel[env_ids] = 0.0
    env.last_torques[env_ids] = 0.0
    if hasattr(env, "last_root_vel"):
        env.last_root_vel[env_ids] = 0.0
    if hasattr(env, "feet_air_time"):
        env.feet_air_time[env_ids] = 0.0
    if hasattr(env, "obs_history_buf"):
        env.obs_history_buf[env_ids] = 0.0
    if hasattr(env, "contact_buf"):
        env.contact_buf[env_ids] = 0.0
    if hasattr(env, "action_history_buf"):
        env.action_history_buf[env_ids] = 0.0
    if hasattr(env, "feet_land_time"):
        env.feet_land_time[env_ids] = 0.0
    if hasattr(env, "deviate_tracking_frames"):
        env.deviate_tracking_frames[env_ids] = 0
    if hasattr(env, "deviate_vel_tracking_frames"):
        env.deviate_vel_tracking_frames[env_ids] = 0
    if hasattr(env, "_viewer_failed_mask"):
        env._viewer_failed_mask[env_ids] = False
    if hasattr(env, "_viewer_failed_elapsed"):
        env._viewer_failed_elapsed[env_ids] = 0.0
    env.reset_buf[env_ids] = 0
    env.episode_length_buf[env_ids] = 0


def set_motion_phase(env, motion_index, start_time_s):
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    motion_ids = torch.full_like(env_ids, motion_index)
    env.reset_idx(env_ids, motion_ids=motion_ids)

    motion_length = float(env._motion_lib.get_motion_length(motion_ids)[0].item())
    clamped_start = float(np.clip(start_time_s, 0.0, max(motion_length - env.dt, 0.0)))
    motion_times = torch.full((env.num_envs,), clamped_start, device=env.device, dtype=torch.float)

    env._motion_ids[env_ids] = motion_ids
    env._motion_time_offsets[env_ids] = motion_times

    (
        root_pos,
        root_rot,
        root_vel,
        root_ang_vel,
        dof_pos,
        dof_vel,
        body_pos,
        root_pos_delta_local,
        root_rot_delta_local,
    ) = env._motion_lib.calc_motion_frame(motion_ids, motion_times)

    root_pos[:, 2] += getattr(env.cfg.motion, "height_offset", 0.0)
    root_pos[:, :2] += env.episode_init_origin[env_ids, :2]

    env._ref_root_pos[env_ids] = root_pos
    env._ref_root_rot[env_ids] = root_rot
    env._ref_root_vel[env_ids] = root_vel
    env._ref_root_ang_vel[env_ids] = root_ang_vel
    env._ref_dof_pos[env_ids] = dof_pos
    env._ref_dof_vel[env_ids] = dof_vel
    env._ref_body_pos[env_ids] = convert_to_global_root_body_pos(
        root_pos=root_pos,
        root_rot=root_rot,
        body_pos=body_pos,
    )
    if hasattr(env, "_ref_root_pos_delta_local"):
        env._ref_root_pos_delta_local[env_ids] = root_pos_delta_local
    if hasattr(env, "_ref_root_rot_delta_local"):
        env._ref_root_rot_delta_local[env_ids] = root_rot_delta_local

    vel_factor = getattr(env, "_reset_ref_vel_factor", 1.0)
    env._reset_dofs(env_ids, env._ref_dof_pos, env._ref_dof_vel * vel_factor)
    env._reset_root_states(
        env_ids=env_ids,
        root_vel=env._ref_root_vel * vel_factor,
        root_quat=env._ref_root_rot,
        root_pos=env._ref_root_pos,
        root_ang_vel=env._ref_root_ang_vel * vel_factor,
    )

    env.gym.simulate(env.sim)
    env.gym.fetch_results(env.sim, True)
    env.gym.refresh_rigid_body_state_tensor(env.sim)
    refresh_sim_tensors(env)
    zero_eval_buffers(env, env_ids)
    env.compute_observations()

    return motion_length, clamped_start


def get_policy_actions(env, policy, normalizer):
    clip_obs = env.cfg.normalization.clip_observations
    obs = torch.clip(env.get_observations(), -clip_obs, clip_obs)
    if normalizer is not None:
        obs = normalizer.normalize(obs.detach())
    else:
        obs = obs.detach()
    return policy(obs, hist_encoding=True)


def get_active_dof_vel(env):
    if hasattr(env, "_active_dof_indices"):
        return env.dof_vel[:, env._active_dof_indices]
    return env.dof_vel


def collect_frame_metrics(env):
    keybody_error = tensor_first_float(env._error_tracking_keybody_pos())
    roll_deg = rad_to_deg(env.roll[0].item())
    pitch_deg = rad_to_deg(env.pitch[0].item())
    stable = abs(roll_deg) <= ROLL_PITCH_STABLE_DEG and abs(pitch_deg) <= ROLL_PITCH_STABLE_DEG

    return {
        "motion_time_s": float(env._get_motion_times()[0].item()),
        "joint_dof_error_deg": rad_to_deg(tensor_first_float(env._error_tracking_joint_dof())),
        "root_translation_error_cm": float(tensor_first_float(env._error_tracking_root_translation()) * 100.0),
        "root_rotation_error_deg": rad_to_deg(tensor_first_float(env._error_tracking_root_rotation())),
        "keybody_error_cm": keybody_error * 100.0,
        "feet_slip_cm_s": float(tensor_first_float(env._error_feet_slip()) * 100.0),
        "roll_deg": roll_deg,
        "pitch_deg": pitch_deg,
        "stable": stable,
    }


def extract_reset_reasons(env, env_index=0):
    reason_keys = {
        "contact": "_debug_contact_force_termination",
        "height": "_debug_height_cutoff",
        "roll": "_debug_roll_cut",
        "pitch": "_debug_pitch_cut",
        "motion_end": "_debug_motion_end",
        "timeout": "_debug_time_out",
        "vel": "_debug_vel_too_large",
        "pose": "_debug_pose_fail",
        "root_pos": "_debug_root_pos_fail",
    }
    reasons = {}
    for key, attr in reason_keys.items():
        if hasattr(env, attr):
            reasons[key] = bool(getattr(env, attr)[env_index].item())
        else:
            reasons[key] = False
    return reasons


def run_single_trial(env, policy, normalizer, motion_index, start_time_s, tail_error_threshold_cm=None):
    motion_length_s, actual_start_s = set_motion_phase(env, motion_index, start_time_s)
    planned_duration_s = max(motion_length_s - actual_start_s, env.dt)
    planned_steps = max(1, int(math.ceil(planned_duration_s / env.dt)))

    frame_records = []
    action_delta_norms = []
    joint_acc_samples = []
    root_velocity_delta_norms = []

    initial_frame = collect_frame_metrics(env)
    initial_frame["time_from_start_s"] = 0.0
    frame_records.append(initial_frame)

    prev_action = None
    prev_dof_vel = get_active_dof_vel(env)[0].detach().cpu().numpy().copy()
    prev_base_lin_vel = env.base_lin_vel[0].detach().cpu().numpy().copy()

    terminated = False
    termination_reasons = {}
    completion_without_early_termination = True
    survived_steps = planned_steps

    for step_idx in range(planned_steps):
        actions = get_policy_actions(env, policy, normalizer)
        curr_action = actions[0].detach().cpu().numpy().copy()
        if prev_action is not None:
            action_delta_norms.append(float(np.linalg.norm(curr_action - prev_action)))
        prev_action = curr_action

        step_output = env.step(actions.detach())
        dones = step_output[3]
        done = bool(dones[0].item())

        if done:
            terminated = True
            termination_reasons = extract_reset_reasons(env)
            early_reason_keys = ("contact", "height", "roll", "pitch", "vel", "pose", "root_pos")
            has_early_reason = any(bool(termination_reasons.get(key, False)) for key in early_reason_keys)
            completion_without_early_termination = bool(termination_reasons.get("motion_end", False)) and not has_early_reason
            survived_steps = step_idx + 1
            break

        frame = collect_frame_metrics(env)
        frame["time_from_start_s"] = float(frame["motion_time_s"] - actual_start_s)
        frame_records.append(frame)

        curr_dof_vel = get_active_dof_vel(env)[0].detach().cpu().numpy().copy()
        joint_acc = np.abs((curr_dof_vel - prev_dof_vel) / env.dt)
        if joint_acc.size > 0:
            joint_acc_samples.append(float(np.sqrt(np.mean(np.square(np.rad2deg(joint_acc))))))
        prev_dof_vel = curr_dof_vel

        curr_base_lin_vel = env.base_lin_vel[0].detach().cpu().numpy().copy()
        root_velocity_delta_norms.append(
            float(np.linalg.norm((curr_base_lin_vel - prev_base_lin_vel) / env.dt))
        )
        prev_base_lin_vel = curr_base_lin_vel

    if not terminated:
        termination_reasons = {"motion_end": True}

    times = [frame["time_from_start_s"] for frame in frame_records]
    keybody_errors = [frame["keybody_error_cm"] for frame in frame_records]
    root_translation_errors = [frame["root_translation_error_cm"] for frame in frame_records]
    root_rotation_errors = [frame["root_rotation_error_deg"] for frame in frame_records]
    stable_flags = [frame["stable"] for frame in frame_records]

    tail_window = max(1, len(keybody_errors) // 10)
    tail_keybody_error_cm = float(np.mean(keybody_errors[-tail_window:])) if keybody_errors else 0.0
    final_stable = bool(stable_flags[-1]) if stable_flags else False
    early_termination = not completion_without_early_termination

    success = completion_without_early_termination and final_stable
    if tail_error_threshold_cm is not None:
        success = success and (tail_keybody_error_cm <= tail_error_threshold_cm)

    return {
        "motion_length_s": motion_length_s,
        "start_time_s": actual_start_s,
        "planned_duration_s": planned_duration_s,
        "planned_steps": planned_steps,
        "survived_steps": survived_steps,
        "survived_duration_s": float(survived_steps * env.dt),
        "survival_ratio": float(survived_steps / max(planned_steps, 1)),
        "completion_without_early_termination": completion_without_early_termination,
        "success": bool(success),
        "early_termination": bool(early_termination),
        "stable_frame_ratio": float(np.mean(stable_flags)) if stable_flags else 0.0,
        "joint_dof_error_deg": float(np.mean([frame["joint_dof_error_deg"] for frame in frame_records])),
        "joint_dof_error_deg_p95": float(np.percentile([frame["joint_dof_error_deg"] for frame in frame_records], 95)),
        "root_translation_error_cm": float(np.mean(root_translation_errors)),
        "root_translation_error_cm_p95": float(np.percentile(root_translation_errors, 95)),
        "root_rotation_error_deg": float(np.mean(root_rotation_errors)),
        "root_rotation_error_deg_p95": float(np.percentile(root_rotation_errors, 95)),
        "keybody_error_cm": float(np.mean(keybody_errors)),
        "keybody_error_cm_p95": float(np.percentile(keybody_errors, 95)),
        "feet_slip_cm_s": float(np.mean([frame["feet_slip_cm_s"] for frame in frame_records])),
        "joint_acc_rms_deg_s2": float(np.mean(joint_acc_samples)) if joint_acc_samples else 0.0,
        "action_delta_mean": float(np.mean(action_delta_norms)) if action_delta_norms else 0.0,
        "root_velocity_smoothness": float(np.mean(root_velocity_delta_norms)) if root_velocity_delta_norms else 0.0,
        "tail_keybody_error_cm": tail_keybody_error_cm,
        "final_stable": final_stable,
        "termination_reasons": termination_reasons,
        "termination_reason_str": ",".join([key for key, value in termination_reasons.items() if value]) or "none",
        "termination_time_s": float(survived_steps * env.dt) if early_termination else None,
        "frame_records": frame_records,
        "time_series": {
            "t": times,
            "keybody_error_cm": keybody_errors,
            "root_translation_error_cm": root_translation_errors,
            "root_rotation_error_deg": root_rotation_errors,
        },
    }


def plot_tracking_overview(motion, trial_result, save_path, dpi):
    time_series = trial_result["time_series"]
    t = time_series["t"]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.5), sharex=True)
    traces = [
        ("keybody_error_cm", "Key-body error (cm)", "#1f77b4"),
        ("root_translation_error_cm", "Root translation error (cm)", "#ff7f0e"),
        ("root_rotation_error_deg", "Root rotation error (deg)", "#2ca02c"),
    ]
    for ax, (key, ylabel, color) in zip(axes, traces):
        ax.plot(t, time_series[key], color=color, linewidth=1.8)
        if trial_result["termination_time_s"] is not None:
            ax.axvline(
                trial_result["termination_time_s"],
                color="#c62828",
                linestyle="--",
                linewidth=1.2,
                label="Early termination",
            )
            ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, linestyle="--")
    axes[-1].set_xlabel("Time from clip start (s)")
    fig.suptitle(f"{motion['motion_id']}: {motion['title_en']}", y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_stability_success(summary_rows, save_path, dpi):
    motion_labels = [row["motion_id"] for row in summary_rows]
    metrics = [
        ("completion_rate", "Completion rate"),
        ("survival_ratio", "Survival ratio"),
        ("stable_frame_ratio", "Stable frame ratio"),
        ("success_rate", "Success rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    axes = axes.flatten()
    x = np.arange(len(motion_labels))
    for ax, (metric, title) in zip(axes, metrics):
        values = [row[metric] * 100.0 for row in summary_rows]
        ax.bar(x, values, color="#4c72b0", width=0.68)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(motion_labels, rotation=15)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Percent (%)")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_continuity(summary_rows, save_path, dpi):
    motion_labels = [row["motion_id"] for row in summary_rows]
    metrics = [
        ("joint_acc_rms_deg_s2", "Joint acceleration RMS (deg/s^2)", "#4c72b0"),
        ("feet_slip_cm_s", "Feet slip (cm/s)", "#dd8452"),
        ("action_delta_mean", "Action delta mean", "#55a868"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(motion_labels))
    for ax, (metric, title, color) in zip(axes, metrics):
        values = [row[metric] for row in summary_rows]
        ax.bar(x, values, color=color, width=0.68)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(motion_labels, rotation=15)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_latex_table(path, summary_rows):
    header = [
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Motion & Joint err. & Root pos. & Root rot. & Key-body & Completion & Success & Joint acc. & Feet slip \\\\",
        " & (deg) & (cm) & (deg) & (cm) & (\\%) & (\\%) & (deg/s$^2$) & (cm/s) \\\\",
        "\\midrule",
    ]
    body = []
    for row in summary_rows:
        body.append(
            (
                f"{row['motion_id']} & "
                f"{row['joint_dof_error_deg']:.2f} & "
                f"{row['root_translation_error_cm']:.2f} & "
                f"{row['root_rotation_error_deg']:.2f} & "
                f"{row['keybody_error_cm']:.2f} & "
                f"{row['completion_rate'] * 100.0:.1f} & "
                f"{row['success_rate'] * 100.0:.1f} & "
                f"{row['joint_acc_rms_deg_s2']:.2f} & "
                f"{row['feet_slip_cm_s']:.2f} \\\\"
            )
        )
    footer = ["\\bottomrule", "\\end{tabular}"]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(header + body + footer) + "\n")


def print_summary(summary_rows):
    print(
        f"{'motion_id':<20}"
        f"{'completion':>12}"
        f"{'success':>12}"
        f"{'keybody_cm':>14}"
        f"{'root_rot_deg':>16}"
        f"{'joint_acc':>14}"
    )
    for row in summary_rows:
        print(
            f"{row['motion_id']:<20}"
            f"{row['completion_rate'] * 100.0:>11.1f}%"
            f"{row['success_rate'] * 100.0:>11.1f}%"
            f"{row['keybody_error_cm']:>14.2f}"
            f"{row['root_rotation_error_deg']:>16.2f}"
            f"{row['joint_acc_rms_deg_s2']:>14.2f}"
        )


def main():
    args = parse_args()
    ensure_dir(args.save_dir)

    selected_motions = load_selected_motions(args.selected_json)
    write_motion_config_if_needed(args.motion_config, selected_motions)

    env = build_env(
        task_name=args.task,
        motion_file=args.motion_config,
        sim_device=args.device,
        seed=args.seed,
    )
    policy, normalizer = build_policy_runner(
        env=env,
        task_name=args.task,
        checkpoint_path=args.checkpoint,
        rl_device=args.device,
    )

    motion_names = [os.path.basename(name) for name in env.motion_names]
    expected_relatives = [motion["relative_pkl_path"] for motion in selected_motions]
    expected_motion_names = [os.path.basename(path) for path in expected_relatives]
    if motion_names != expected_motion_names:
        raise ValueError(
            "Motion order mismatch between environment and selected_motions.json. "
            f"env.motion_names={motion_names}, selected={expected_motion_names}"
        )

    summary_rows = []
    phase_trial_rows = []
    manifest = {
        "task": args.task,
        "checkpoint": args.checkpoint,
        "motion_config": args.motion_config,
        "selected_json": args.selected_json,
        "save_dir": args.save_dir,
        "num_start_phases": args.num_start_phases,
        "metrics": {
            "joint_dof_error_deg": "Mean absolute active-DOF tracking error.",
            "root_translation_error_cm": "Mean absolute root translation error.",
            "root_rotation_error_deg": "Mean quaternion angular error of root orientation.",
            "keybody_error_cm": "Mean absolute key-body position error in the env definition.",
            "feet_slip_cm_s": "Mean feet slip metric reported by the env, converted to cm/s scale.",
            "completion_rate": "Fraction of multi-start trials that reach motion end without early termination.",
            "survival_ratio": "Mean survived steps divided by planned steps across multi-start trials.",
            "stable_frame_ratio": "Fraction of frames with |roll| and |pitch| not exceeding 20 deg.",
            "success_rate": "Completion plus tail key-body error and final stability constraints.",
            "joint_acc_rms_deg_s2": "RMS of finite-difference active-DOF velocity changes.",
            "action_delta_mean": "Mean norm of action differences between consecutive policy steps.",
            "root_velocity_smoothness": "Mean norm of finite-difference base linear velocity.",
        },
        "motions": [],
    }

    for motion_index, motion in enumerate(selected_motions):
        full_clip_result = run_single_trial(
            env=env,
            policy=policy,
            normalizer=normalizer,
            motion_index=motion_index,
            start_time_s=0.0,
            tail_error_threshold_cm=None,
        )
        full_clip_mean_keybody_cm = full_clip_result["keybody_error_cm"]
        tail_threshold_cm = 1.5 * full_clip_mean_keybody_cm

        phase_trials = []
        motion_length_s = full_clip_result["motion_length_s"]
        if args.num_start_phases == 1:
            phase_start_times = [0.0]
        else:
            phase_start_times = np.linspace(0.0, max(motion_length_s - env.dt, 0.0), args.num_start_phases).tolist()

        for phase_index, start_time_s in enumerate(phase_start_times):
            trial_result = run_single_trial(
                env=env,
                policy=policy,
                normalizer=normalizer,
                motion_index=motion_index,
                start_time_s=start_time_s,
                tail_error_threshold_cm=tail_threshold_cm,
            )
            phase_trials.append(trial_result)

            phase_trial_rows.append(
                {
                    "motion_id": motion["motion_id"],
                    "phase_index": phase_index,
                    "start_time_s": round(trial_result["start_time_s"], 6),
                    "planned_duration_s": round(trial_result["planned_duration_s"], 6),
                    "survived_duration_s": round(trial_result["survived_duration_s"], 6),
                    "survival_ratio": round(trial_result["survival_ratio"], 6),
                    "completed": int(trial_result["completion_without_early_termination"]),
                    "early_termination": int(trial_result["early_termination"]),
                    "success": int(trial_result["success"]),
                    "stable_frame_ratio": round(trial_result["stable_frame_ratio"], 6),
                    "joint_dof_error_deg": round(trial_result["joint_dof_error_deg"], 6),
                    "root_translation_error_cm": round(trial_result["root_translation_error_cm"], 6),
                    "root_rotation_error_deg": round(trial_result["root_rotation_error_deg"], 6),
                    "keybody_error_cm": round(trial_result["keybody_error_cm"], 6),
                    "feet_slip_cm_s": round(trial_result["feet_slip_cm_s"], 6),
                    "joint_acc_rms_deg_s2": round(trial_result["joint_acc_rms_deg_s2"], 6),
                    "action_delta_mean": round(trial_result["action_delta_mean"], 6),
                    "root_velocity_smoothness": round(trial_result["root_velocity_smoothness"], 6),
                    "termination_reason": trial_result["termination_reason_str"],
                }
            )

        completion_rate = float(np.mean([trial["completion_without_early_termination"] for trial in phase_trials]))
        survival_ratio = float(np.mean([trial["survival_ratio"] for trial in phase_trials]))
        stable_frame_ratio = float(np.mean([trial["stable_frame_ratio"] for trial in phase_trials]))
        success_rate = float(np.mean([trial["success"] for trial in phase_trials]))
        termination_count = int(np.sum([trial["early_termination"] for trial in phase_trials]))

        summary_row = {
            "motion_id": motion["motion_id"],
            "title_cn": motion["title_cn"],
            "title_en": motion["title_en"],
            "frames": len(full_clip_result["frame_records"]),
            "duration_s": round(full_clip_result["planned_duration_s"], 6),
            "joint_dof_error_deg": round(full_clip_result["joint_dof_error_deg"], 6),
            "joint_dof_error_deg_p95": round(full_clip_result["joint_dof_error_deg_p95"], 6),
            "root_translation_error_cm": round(full_clip_result["root_translation_error_cm"], 6),
            "root_translation_error_cm_p95": round(full_clip_result["root_translation_error_cm_p95"], 6),
            "root_rotation_error_deg": round(full_clip_result["root_rotation_error_deg"], 6),
            "root_rotation_error_deg_p95": round(full_clip_result["root_rotation_error_deg_p95"], 6),
            "keybody_error_cm": round(full_clip_result["keybody_error_cm"], 6),
            "keybody_error_cm_p95": round(full_clip_result["keybody_error_cm_p95"], 6),
            "feet_slip_cm_s": round(full_clip_result["feet_slip_cm_s"], 6),
            "joint_acc_rms_deg_s2": round(full_clip_result["joint_acc_rms_deg_s2"], 6),
            "action_delta_mean": round(full_clip_result["action_delta_mean"], 6),
            "root_velocity_smoothness": round(full_clip_result["root_velocity_smoothness"], 6),
            "completion_rate": round(completion_rate, 6),
            "survival_ratio": round(survival_ratio, 6),
            "stable_frame_ratio": round(stable_frame_ratio, 6),
            "termination_count": termination_count,
            "success_rate": round(success_rate, 6),
            "full_clip_completed": int(full_clip_result["completion_without_early_termination"]),
            "full_clip_early_termination": int(full_clip_result["early_termination"]),
            "full_clip_termination_time_s": (
                round(full_clip_result["termination_time_s"], 6)
                if full_clip_result["termination_time_s"] is not None
                else ""
            ),
        }
        summary_rows.append(summary_row)

        tracking_plot_path = os.path.join(
            args.save_dir, f"tracking_overview_{motion['motion_id']}.png"
        )
        plot_tracking_overview(
            motion=motion,
            trial_result=full_clip_result,
            save_path=tracking_plot_path,
            dpi=args.plot_dpi,
        )

        manifest["motions"].append(
            {
                "motion_id": motion["motion_id"],
                "title_cn": motion["title_cn"],
                "title_en": motion["title_en"],
                "relative_pkl_path": motion["relative_pkl_path"],
                "tracking_overview": tracking_plot_path,
                "tail_keybody_error_threshold_cm": tail_threshold_cm,
            }
        )

    summary_csv_path = os.path.join(args.save_dir, "tracking_summary.csv")
    phase_csv_path = os.path.join(args.save_dir, "tracking_phase_trials.csv")
    latex_path = os.path.join(args.save_dir, "tracking_summary_paper.tex")
    stability_plot_path = os.path.join(args.save_dir, "stability_success_summary.png")
    continuity_plot_path = os.path.join(args.save_dir, "continuity_summary.png")
    manifest_path = os.path.join(args.save_dir, "evaluation_manifest.json")

    write_csv(
        summary_csv_path,
        summary_rows,
        fieldnames=[
            "motion_id",
            "title_cn",
            "title_en",
            "frames",
            "duration_s",
            "joint_dof_error_deg",
            "joint_dof_error_deg_p95",
            "root_translation_error_cm",
            "root_translation_error_cm_p95",
            "root_rotation_error_deg",
            "root_rotation_error_deg_p95",
            "keybody_error_cm",
            "keybody_error_cm_p95",
            "feet_slip_cm_s",
            "joint_acc_rms_deg_s2",
            "action_delta_mean",
            "root_velocity_smoothness",
            "completion_rate",
            "survival_ratio",
            "stable_frame_ratio",
            "termination_count",
            "success_rate",
            "full_clip_completed",
            "full_clip_early_termination",
            "full_clip_termination_time_s",
        ],
    )
    write_csv(
        phase_csv_path,
        phase_trial_rows,
        fieldnames=[
            "motion_id",
            "phase_index",
            "start_time_s",
            "planned_duration_s",
            "survived_duration_s",
            "survival_ratio",
            "completed",
            "early_termination",
            "success",
            "stable_frame_ratio",
            "joint_dof_error_deg",
            "root_translation_error_cm",
            "root_rotation_error_deg",
            "keybody_error_cm",
            "feet_slip_cm_s",
            "joint_acc_rms_deg_s2",
            "action_delta_mean",
            "root_velocity_smoothness",
            "termination_reason",
        ],
    )
    write_latex_table(latex_path, summary_rows)
    plot_stability_success(summary_rows, stability_plot_path, args.plot_dpi)
    plot_continuity(summary_rows, continuity_plot_path, args.plot_dpi)

    manifest["outputs"] = {
        "tracking_summary_csv": summary_csv_path,
        "tracking_phase_trials_csv": phase_csv_path,
        "tracking_summary_paper_tex": latex_path,
        "stability_success_summary_png": stability_plot_path,
        "continuity_summary_png": continuity_plot_path,
    }
    manifest["example_command"] = (
        f"/home/qsh/miniconda3/envs/twist2/bin/python "
        f"{LEGGED_GYM_ROOT_DIR}/legged_gym/scripts/paper_eval_g1_tracking.py "
        f"--task {args.task} "
        f"--checkpoint /path/to/your/model_xxxxx.pt "
        f"--motion-config {args.motion_config} "
        f"--selected-json {args.selected_json} "
        f"--save-dir {args.save_dir} "
        f"--device {args.device} "
        f"--num-start-phases {args.num_start_phases}"
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print_summary(summary_rows)
    print(f"[paper-eval] wrote {summary_csv_path}")
    print(f"[paper-eval] wrote {phase_csv_path}")
    print(f"[paper-eval] wrote {latex_path}")
    print(f"[paper-eval] wrote {stability_plot_path}")
    print(f"[paper-eval] wrote {continuity_plot_path}")
    print(f"[paper-eval] wrote {manifest_path}")


if __name__ == "__main__":
    main()
