# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL (Isaac Lab 3.0 launch lifecycle)."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

# Warp captures ``enable_backward`` when a module is created, which happens at
# import time, so it has to be set before importing anything that defines Warp
# kernels (same as the official Isaac Lab 3.0 entrypoints).
import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Agent config entry point key."
)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--export",
    action="store_true",
    default=False,
    help="Export the loaded policy to TorchScript and ONNX in <run_dir>/exported (off by default).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append Isaac Lab 3.0 launcher cli args
# (no --viz passed => headless by default; `unitree_rl_lab.sh -p` overrides with --viz kit)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

"""Rest everything follows."""

import importlib.metadata as metadata
import os
import time
import traceback

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

# This repository's runners, configs and checkpoint layout are validated
# against rsl-rl-lib 5.5.1 (the version Isaac Lab 3.0 ships).
# Floor: 5.5.1.  Ceiling: 6.x is not validated yet (runner/config/checkpoint
# APIs may change) and is rejected until a 6.x run has been verified.
RSL_RL_MIN_VERSION = "5.5.1"
RSL_RL_MAX_EXCLUSIVE = "6.0.0"
installed_version = metadata.version("rsl-rl-lib")
if not (
    version.parse(RSL_RL_MIN_VERSION) <= version.parse(installed_version)
    < version.parse(RSL_RL_MAX_EXCLUSIVE)
):
    print(
        f"Unsupported RSL-RL version: '{installed_version}'."
        f" Supported range is ['{RSL_RL_MIN_VERSION}', '{RSL_RL_MAX_EXCLUSIVE}')."
        f" To install the validated version, run:\n\n\tuv pip install rsl-rl-lib=={RSL_RL_MIN_VERSION}\n"
    )
    exit(1)

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_tasks.utils.hydra import resolve_task_config

import unitree_rl_lab.tasks  # noqa: F401


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent.

    Must run inside ``launch_simulation(env_cfg, args_cli)``: the launcher has already
    resolved ``env_cfg.sim.device`` (including ``--device`` / ``--distributed``).
    """

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.disable_fabric:
        env_cfg.sim.use_fabric = False

    # Sanitize the agent cfg for the installed rsl-rl: drops the legacy model
    # fields that dataclass defaults leave behind, which the model constructors
    # of rsl-rl 5.5.1 do not accept.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # Keep the inference policy on the device the launcher assigned to the
    # simulation (--device), mirroring train.py.
    agent_cfg.device = env_cfg.sim.device

    # Match train.py: pass the CLI seed to the environment so play starts from
    # a reproducible state for a given --seed.
    env_cfg.seed = agent_cfg.seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    else:
        # Shared with train: local file path, remote path, or checkpoint name
        # under the experiment directory (agent_cfg.load_checkpoint carries
        # the --checkpoint value set by update_rsl_rl_cfg above).
        resume_path = cli_args.resolve_checkpoint_path(log_root_path, agent_cfg.load_checkpoint, agent_cfg.load_run)

    log_dir = os.path.dirname(resume_path)

    # Isaac Lab 3.0 video recording: VideoRecorderCfg on the env config, wired after launch.
    apply_video_recording(env_cfg, log_dir, args_cli, subdir="play", checkpoint_path=resume_path)

    # The Kit visualizer lazily imports ``omni.replicator.core`` on the first RGB capture, but
    # the default Kit experience does not pre-load that extension. Only enable it when a
    # recorder actually captures from the Kit visualizer; other visualizers and sensor
    # sources do not need it.
    if cli_args.video_sources_use_kit_visualizer(env_cfg):
        from isaaclab.sim.utils import enable_extension

        enable_extension("omni.replicator.core")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    export_failed = False
    try:
        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # The policy may load fine while the interface it was trained with has
        # changed (obs/action order, scales, backend, ...); verify against the
        # run's dumped params before running inference.
        cli_args.verify_resume_cfg_compat(resume_path, env_cfg, agent_cfg, env.unwrapped)
        # load previously trained model
        if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            from rsl_rl.runners import DistillationRunner

            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        runner.load(resume_path)

        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        # Optionally export the trained policy to JIT and ONNX formats.  Export
        # is opt-in so that plain playback works on read-only checkpoint dirs,
        # and an export failure never blocks observation; a failed explicit
        # --export is only surfaced through the process exit code (see below).
        if args_cli.export:
            export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
            # Keep the two formats independent: one failing must not skip the other.
            try:
                runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            except Exception:
                export_failed = True
                print("[WARN] TorchScript export failed; continuing playback:\n" + traceback.format_exc())
            try:
                runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
            except Exception:
                export_failed = True
                print("[WARN] ONNX export failed; continuing playback:\n" + traceback.format_exc())

        dt = env.unwrapped.step_dt

        # reset environment
        obs = env.get_observations()
        timestep = 0
        # simulate environment.  Isaac Lab 3.0 exposes the visualizer lifecycle
        # on the simulation context: with a visualizer open, is_running() goes
        # False once the last window is closed; without one it stays True until
        # Ctrl+C (or the video clip completes).
        try:
            while env.unwrapped.sim.is_running():
                start_time = time.time()
                with torch.inference_mode():
                    actions = policy(obs)
                    obs, _, dones, _ = env.step(actions)
                    policy.reset(dones)
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)
        except KeyboardInterrupt:
            pass
    finally:
        # Always release the environment, even if checkpoint loading, export,
        # Ctrl+C, or a runtime error interrupts playback; the launcher context
        # handles runtime teardown.
        env.close()

    # Plain playback stays exit 0, but an explicit --export request that did
    # not fully succeed must be visible to automation via the exit code.
    if args_cli.export and export_failed:
        print("[ERROR] One or more policy exports failed; see warnings above.")
        sys.exit(1)


if __name__ == "__main__":
    # Resolve task and agent configuration using Isaac Lab 3.0 GA API.
    # play_mode=True triggers the env cfg's play_mode() overrides (num_envs, terrain,
    # episode length, ...); must happen before launch so the launcher can scan the config.
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task,
        args_cli.agent,
        play_mode=True,
    )
    # Pre-inject a headless Kit visualizer when --video is set (no-op otherwise).
    pre_launch_video_config(env_cfg, args_cli)
    # Launch the runtimes required by the resolved config (Kit / Newton / PhysX as selected).
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
