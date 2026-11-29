# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import os
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--seed", type=int, default=None, help="Seed used for the environment and agent.")
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", action="store_true", default=None, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices={"wandb", "tensorboard", "neptune"}, help="Logger module to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="Name of the logging project when using wandb or neptune."
    )


def video_sources_use_kit_visualizer(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg) -> bool:
    """Return True if any declared video recorder captures from the Kit visualizer.

    Shared by the train and play entrypoints so both enable ``omni.replicator.core``
    under the same condition. Call it after ``apply_video_recording`` so the default
    recorder that call may add is taken into account.
    """
    for cfg in getattr(env_cfg, "video_recorders", None) or []:
        source = str(getattr(cfg, "source", "") or "")
        if not source.startswith("visualizer"):
            continue
        parts = source.split(":")
        viz_type = parts[1] if len(parts) > 1 else ""
        # A bare "visualizer" auto-picks the first available visualizer; the pre-launch
        # video setup injects a headless Kit visualizer for exactly that case.
        if viz_type in ("", "kit"):
            return True
    return False


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlOnPolicyRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for RSL-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    # load the default configuration
    rslrl_cfg: RslRlOnPolicyRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    if rslrl_cfg.experiment_name == "":
        rslrl_cfg.experiment_name = task_name.lower().replace("-", "_").removesuffix("_play")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlOnPolicyRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for RSL-RL agent based on inputs.

    Args:
        agent_cfg: The configuration for RSL-RL agent.
        args_cli: The command line arguments.

    Returns:
        The updated configuration for RSL-RL agent based on inputs.
    """
    # override the default configuration with CLI arguments
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        # randomly sample a seed if seed = -1
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    # set the project name for wandb and neptune
    if agent_cfg.logger in {"wandb", "neptune"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name

    if agent_cfg.experiment_name == "":
        task_name = args_cli.task
        agent_cfg.experiment_name = task_name.lower().replace("-", "_").removesuffix("_play")

    return agent_cfg


def resolve_checkpoint_path(log_root_path: str, checkpoint: str | None, load_run: str | None) -> str:
    """Resolve the checkpoint to load. Shared by the train and play entrypoints.

    Resolution order for ``checkpoint``:
      1. existing local file (absolute or relative) -> used as-is;
      2. remote path (contains ``"://"``) -> fetched via ``retrieve_file_path``;
      3. a path-like name (contains a directory separator) that does not exist ->
         ``FileNotFoundError`` (a mistyped local path must not silently fall
         through to the experiment-directory search);
      4. anything else is treated as a checkpoint name looked up under
         ``log_root_path`` with ``get_checkpoint_path`` (train-style resume).

    When ``checkpoint`` is empty, resolves to the latest checkpoint of the
    selected (or latest) run under ``log_root_path``.
    """
    from isaaclab.utils.assets import retrieve_file_path
    from isaaclab_tasks.utils import get_checkpoint_path

    if checkpoint:
        if os.path.isfile(checkpoint):
            return os.path.abspath(checkpoint)
        if "://" in checkpoint:
            return retrieve_file_path(checkpoint)
        # A path-like name (contains a separator, or ./ / ../ / \ prefix) that is
        # not an existing file is almost certainly a mistyped local path, not a
        # checkpoint name; fail fast instead of silently falling through to the
        # experiment-directory search below.
        if os.sep in checkpoint or (os.altsep is not None and os.altsep in checkpoint):
            raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint!r}")
    return get_checkpoint_path(log_root_path, load_run, checkpoint)


def verify_resume_cfg_compat(resume_path: str, env_cfg, agent_cfg) -> None:
    """Verify the checkpoint's training-time config matches the current config.

    Weight files load fine whenever tensor *shapes* are unchanged, but silently
    produce wrong behavior when the *meaning* of a dimension changes: obs term
    order or scale, action/joint order, actor/critic group routing, or the
    physics backend.  This check compares the current env/agent config against
    the ``params/env.yaml`` and ``params/agent.yaml`` dumped next to the run's
    checkpoints and exits with a clear error on any mismatch.

    Checkpoints without ``params/`` (pre-3.0 layout) cannot be verified; a
    warning is printed and loading proceeds.
    """
    import sys

    import yaml

    params_dir = os.path.join(os.path.dirname(resume_path), "params")
    env_yaml_path = os.path.join(params_dir, "env.yaml")
    agent_yaml_path = os.path.join(params_dir, "agent.yaml")
    if not (os.path.isfile(env_yaml_path) and os.path.isfile(agent_yaml_path)):
        print(
            f"[WARN] No params/ directory found next to {resume_path}; "
            "skipping checkpoint/config compatibility verification."
        )
        return

    # NOTE: use unsafe_load, not safe_load.  isaaclab's dump_yaml writes these
    # files with the full dumper, so they contain !!python/tuple and
    # !!python/object tags that safe_load cannot construct.  The files are
    # produced by our own training process, so parsing them is safe in
    # practice; the result is only used for config comparison, never exec'd.
    with open(env_yaml_path) as f:
        old_env = yaml.unsafe_load(f) or {}
    with open(agent_yaml_path) as f:
        old_agent = yaml.unsafe_load(f) or {}

    issues: list[str] = []

    # --- observation groups (actor/critic routing + obs term names/order) ---
    old_obs_groups = old_agent.get("obs_groups")
    cur_obs_groups = getattr(agent_cfg, "obs_groups", None) or {}
    if isinstance(old_obs_groups, dict) and old_obs_groups:
        if cur_obs_groups != dict(old_obs_groups):
            issues.append(
                "obs_groups changed: checkpoint was trained with "
                f"{old_obs_groups!r}, current config is {dict(cur_obs_groups)!r}"
            )

    # --- observation term order inside each group ---
    # Swapping two same-dimension obs terms loads fine but silently produces
    # wrong policies; the group *names* above cannot catch that.
    old_obs = old_env.get("observations") or {}
    cur_obs_raw = getattr(env_cfg, "observations", None)
    if isinstance(cur_obs_raw, dict):
        cur_obs = cur_obs_raw
    elif cur_obs_raw is None:
        cur_obs = {}
    else:
        cur_obs = {k: v for k, v in vars(cur_obs_raw).items() if not k.startswith("_")}
    if old_obs or cur_obs:
        for group_name in dict.fromkeys(list(old_obs) + list(cur_obs)):
            old_group = old_obs.get(group_name)
            cur_group = cur_obs.get(group_name)
            if old_group is None:
                issues.append(f"observation group {group_name!r} is new; not present in the checkpoint config")
                continue
            if cur_group is None:
                issues.append(f"observation group {group_name!r} was removed from the current config")
                continue
            old_terms = _obs_term_names(old_group)
            cur_terms = _obs_term_names(cur_group)
            if old_terms != cur_terms:
                issues.append(
                    f"observation group {group_name!r} term names/order changed: "
                    f"checkpoint {old_terms!r}, current {cur_terms!r}"
                )

    # --- actions: term names, order, and scale/offset per term ---
    old_actions = (old_env.get("actions") or {})
    cur_actions_raw = getattr(env_cfg, "actions", None)
    # Manager-based envs store action terms as attributes on the ActionsCfg
    # class; plain dicts are accepted as well (e.g. in tests).
    if isinstance(cur_actions_raw, dict):
        cur_actions = cur_actions_raw
    elif cur_actions_raw is None:
        cur_actions = {}
    else:
        cur_actions = {k: v for k, v in vars(cur_actions_raw).items() if not k.startswith("_")}
    if old_actions and cur_actions:
        old_names = list(old_actions)
        cur_names = list(cur_actions)
        if old_names != cur_names:
            issues.append(f"action terms changed: checkpoint {old_names!r}, current {cur_names!r}")
        else:
            for name in old_names:
                old_term = old_actions[name] or {}
                cur_term = cur_actions[name] or {}
                for key in ("scale", "offset"):
                    if key in old_term and hasattr(cur_term, key):
                        if _as_float_list(old_term[key]) != _as_float_list(getattr(cur_term, key)):
                            issues.append(f"action term {name!r} {key} changed")

    # --- robot joints: names and order ---
    old_joints = ((old_env.get("scene") or {}).get("robot") or {}).get("joint_names")
    cur_joints = getattr(getattr(env_cfg, "scene", None), "robot", None)
    cur_joints = getattr(cur_joints, "joint_names", None) if cur_joints is not None else None
    if old_joints and cur_joints and list(old_joints) != list(cur_joints):
        issues.append(f"robot joint_names changed: checkpoint {list(old_joints)!r}, current {list(cur_joints)!r}")

    # --- physics backend (heuristic: NewtonCfg carries a nested solver_cfg) ---
    old_backend = _infer_backend((old_env.get("sim") or {}).get("physics") or {})
    cur_physics = getattr(getattr(env_cfg, "sim", None), "physics", None)
    cur_backend = _infer_backend(vars(cur_physics) if cur_physics is not None else {})
    if old_backend and cur_backend and old_backend != cur_backend:
        issues.append(
            f"physics backend changed: checkpoint was trained on {old_backend!r}, current config uses {cur_backend!r}"
        )

    if issues:
        print(f"[ERROR] Checkpoint {resume_path} was trained with a different interface:")
        for issue in issues:
            print(f"  - {issue}")
        print(
            "The weights may load without error but the behavior will be wrong. "
            "Aborting; retrain, or pass --load_run/--checkpoint to a compatible run."
        )
        sys.exit(1)
    print(f"[INFO] Checkpoint config compatibility verified against {params_dir}")


def _obs_term_names(group) -> list[str]:
    """Ordered obs term names from a dumped group dict or an ObsGroup instance.

    Dumped groups mix group-level scalar fields with per-term dicts (which
    carry a ``func`` key); live groups mix group fields with ObsTerm
    instances (which carry a ``func`` attribute).
    """
    if isinstance(group, dict):
        return [k for k, v in group.items() if isinstance(v, dict) and "func" in v]
    return [k for k, v in vars(group).items() if not k.startswith("_") and hasattr(v, "func")]


def _as_float_list(value) -> list[float] | None:
    """Normalize a scalar or list to a list of floats for comparison, or None."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    if isinstance(value, (int, float)):
        return [float(value)]
    return None


def _infer_backend(physics_cfg) -> str | None:
    """Best-effort physics backend detection from a config dict or instance attrs."""
    if not physics_cfg:
        return None
    fields = set(physics_cfg)
    if "solver_cfg" in fields or "num_substeps" in fields:
        return "newton"
    if "solver_type" in fields or "gpu_max_rigid_patch_count" in fields:
        return "physx"
    return None
