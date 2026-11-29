# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL (Isaac Lab 3.0 launch lifecycle)."""

"""Launch Isaac Sim Simulator first."""

import sys

# Warp captures ``enable_backward`` when a module is created, which happens at
# import time, so it has to be set before importing anything that defines Warp
# kernels (same as the official Isaac Lab 3.0 entrypoints).
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym

# Register Unitree tasks through the installed package path (the same single
# entry point used by play and list_envs) before building the --task choices.
import unitree_rl_lab.tasks  # noqa: F401

tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse

import argcomplete

from isaaclab.app import add_launcher_args, launch_simulation

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, choices=tasks, help="Name of the task.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument(
    "--run_timestamp",
    type=str,
    default=None,
    help="Timestamp naming the run folder. Pass the same value on every rank of a "
    "distributed launch so all ranks share one log directory (train_multigpu-style).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append Isaac Lab 3.0 launcher cli args
add_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()

# In distributed runs every rank must agree on the run folder before any
# process touches the filesystem.  A per-process timestamp can drift across
# ranks that start a second apart, so require the shared --run_timestamp
# instead of silently producing per-rank log directories.
if args_cli.distributed and not args_cli.run_timestamp:
    parser.error(
        "--distributed requires --run_timestamp: pass the same value on every "
        "rank so all ranks share one log directory."
    )
if args_cli.distributed and (args_cli.seed is None or args_cli.seed == -1):
    print(
        "[WARN] Distributed run without a fixed --seed: each rank samples its own "
        "base seed (base + rank), so the run is not reproducible. Pass --seed for "
        "reproducible multi-GPU training."
    )

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

"""Check for the supported RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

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

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
import traceback
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.hydra import resolve_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent.

    Must run inside ``launch_simulation(env_cfg, args_cli)``: the launcher has already
    resolved ``env_cfg.sim.device`` (including ``--device`` / ``--distributed``).
    """

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # Fail fast on the classic misfire: --checkpoint was given but --resume was
    # not, which would silently train from scratch instead of resuming.
    if args_cli.checkpoint is not None and not agent_cfg.resume and agent_cfg.algorithm.class_name != "Distillation":
        parser.error(
            f"--checkpoint {args_cli.checkpoint!r} was given without --resume; the checkpoint "
            "would be ignored and training would start from scratch. "
            "Add --resume to continue training (use play.py to evaluate a checkpoint)."
        )

    # Keep the PPO networks and rollout storage on the same device the
    # launcher assigned to the simulation (--device), not only for distributed
    # runs: otherwise `--device cuda:N` would leave the policy on cuda:0.
    agent_cfg.device = env_cfg.sim.device

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed

    # rank of this process (RANK is only set in distributed runs; defaults to 0)
    rank = int(os.getenv("RANK", "0"))

    # multi-gpu training configuration
    if args_cli.distributed:
        # set seed to have diversity in different threads
        seed = agent_cfg.seed + rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    # In distributed runs every rank must derive the same folder; --run_timestamp
    # carries one shared launch timestamp (the official 3.0 multigpu entrypoints
    # pass it the same way), falling back to a per-process timestamp otherwise.
    log_dir = args_cli.run_timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # Isaac Lab 3.0 video recording: VideoRecorderCfg on the env config, wired after launch.
    apply_video_recording(env_cfg, log_dir, args_cli)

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

    try:
        # save resume path before creating a new log_dir
        if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
            resume_path = cli_args.resolve_checkpoint_path(
                log_root_path, agent_cfg.load_checkpoint, agent_cfg.load_run
            )

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # Sanitize the agent cfg for the installed rsl-rl: drops the legacy model
        # fields that dataclass defaults leave behind, which the model constructors
        # of rsl-rl 5.5.1 do not accept.
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # create runner from rsl-rl
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
        # write git state to logs
        runner.add_git_repo_to_log(__file__)
        # load the checkpoint
        if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            # The weights may load fine while the interface they were trained
            # with has changed (obs/action order, scales, backend, ...);
            # verify against the run's dumped params before loading.
            if agent_cfg.resume:
                cli_args.verify_resume_cfg_compat(resume_path, env_cfg, agent_cfg, env.unwrapped)
            # load previously trained model
            runner.load(resume_path)

        if rank == 0:
            # Only rank 0 owns the shared files in the log directory; in
            # distributed runs the ranks can land in the same directory and
            # would race on these writes.
            # dump the configuration into log-directory
            dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
            dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
            # Also persist the *resolved* interface (actual joint order, per-term
            # observation dims) so resume checks can compare against the
            # interface the weights were trained on, not just the config text.
            cli_args.dump_resolved_interface(env.unwrapped, os.path.join(log_dir, "params"))
            # Delayed import: unitree_rl_lab.utils.export_deploy_cfg transitively pulls in
            # site-packages `pxr` modules, which must not be imported before the Kit app
            # starts (its extensions load their own matching pxr shared libraries).
            from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

            # The deploy config export reads manager internals and is optional
            # for training; a failure here must not abort the run.
            try:
                export_deploy_cfg(env.unwrapped, log_dir)
            except Exception:
                print("[WARN] Deploy config export failed; continuing training:\n" + traceback.format_exc())
            # copy the environment configuration file to the log directory
            shutil.copy(
                inspect.getfile(env_cfg.__class__),
                os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
            )

        # run training
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        # Always release the environment, even if wrapper setup, checkpoint
        # loading, or training itself fails; the launcher context handles
        # runtime teardown.
        env.close()


if __name__ == "__main__":
    # Resolve task and agent configuration using Isaac Lab 3.0 GA API
    # (must happen before launch so the launcher can scan the resolved config).
    env_cfg, agent_cfg = resolve_task_config(
        args_cli.task,
        "rsl_rl_cfg_entry_point",
    )
    # Pre-inject a headless Kit visualizer when --video is set (no-op otherwise).
    pre_launch_video_config(env_cfg, args_cli)
    # Launch the runtimes required by the resolved config (Kit / Newton / PhysX as selected).
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
