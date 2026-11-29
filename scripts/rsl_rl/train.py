# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL (Isaac Lab 3.0 launch lifecycle)."""

"""Launch Isaac Sim Simulator first."""

import pathlib
import sys

# Warp captures ``enable_backward`` when a module is created, which happens at
# import time, so it has to be set before importing anything that defines Warp
# kernels (same as the official Isaac Lab 3.0 entrypoints).
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401

sys.path.pop(0)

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
parser.add_argument("--task", type=str, default=None, choices=tasks, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument(
    "--physics",
    type=str,
    choices=["physx", "isaacsim_physx", "newton_mjwarp", "newton_vbd", "ovphysx"],
    default=None,
    help="Physics backend override. Default: use the preset defined in the environment config (physx).",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append Isaac Lab 3.0 launcher cli args
add_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

"""Check for the supported RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

# Isaac Lab 3.0 officially supports rsl-rl-lib==5.5.1.
RSL_RL_VERSION = "5.5.1"
if version.parse(metadata.version("rsl-rl-lib")) < version.parse(RSL_RL_VERSION):
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is:"
        f" '{metadata.version('rsl-rl-lib')}' and required version is: '{RSL_RL_VERSION}'.\nTo install the"
        f" correct version, run:\n\n\tuv pip install rsl-rl-lib=={RSL_RL_VERSION}\n"
    )
    exit(1)

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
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
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import resolve_task_config

import unitree_rl_lab.tasks  # noqa: F401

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

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed

    # multi-gpu training configuration
    if args_cli.distributed:
        agent_cfg.device = env_cfg.sim.device
        # set seed to have diversity in different threads
        rank = int(os.getenv("RANK", "0"))
        seed = agent_cfg.seed + rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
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

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Sanitize the agent cfg for the installed rsl-rl: drops the legacy model
    # fields that dataclass defaults leave behind, which the model constructors
    # of rsl-rl 5.5.1 do not accept.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # RslRlVecEnvWrapper resets once in its constructor without passing a seed.
    # Manager and Direct env construction consume random numbers in different
    # orders, so that implicit reset can produce different initial rollout
    # states for otherwise identical tasks.  Re-seed and reset the underlying
    # env explicitly before the runner observes it.
    if agent_cfg.seed is not None:
        try:
            env.env.reset(seed=agent_cfg.seed)
        except TypeError:
            env.env.reset()
    # Environment construction/reset also consumes random numbers.  Reset the
    # RL RNG immediately before creating the runner so policy initialization and
    # action sampling start from the same state across workflows.
    torch.manual_seed(agent_cfg.seed)

    # create runner from rsl-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    # Delayed import: unitree_rl_lab.utils.export_deploy_cfg transitively pulls in
    # site-packages `pxr` modules, which must not be imported before the Kit app
    # starts (its extensions load their own matching pxr shared libraries).
    from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

    export_deploy_cfg(env.unwrapped, log_dir)
    # copy the environment configuration file to the log directory
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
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
