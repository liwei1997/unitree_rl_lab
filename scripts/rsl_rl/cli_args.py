# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import dataclasses
import json
import numbers
import os
import random
import sys
from typing import TYPE_CHECKING

import yaml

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


def verify_resume_cfg_compat(resume_path: str, env_cfg, agent_cfg, env=None) -> None:
    """Verify the checkpoint's training-time config matches the current config.

    Weight files load fine whenever tensor *shapes* are unchanged, but silently
    produce wrong behavior when the *meaning* of a dimension changes: obs term
    order or scale, action/joint order, actor/critic group routing, or the
    physics backend.  This check compares the current env/agent config against
    the ``params/env.yaml`` and ``params/agent.yaml`` dumped next to the run's
    checkpoints and exits with a clear error on any mismatch.

    Observation terms are compared field by field (func/params/scale/clip/
    history_length/modifiers); ``noise`` is excluded because play_mode()
    legitimately disables it and it never changes the network interface.
    Action terms compare scale/offset/clip, including dict-valued per-joint
    values.  If a live ``env`` (the unwrapped ManagerBasedRLEnv) is given and
    the run has a ``params/interface.json`` (resolved joint order and per-term
    observation dims, dumped by train at startup), the resolved interface is
    verified as well, catching changes hidden behind ".*" regexes.

    Checkpoints without ``params/`` (pre-3.0 layout) cannot be verified; a
    warning is printed and loading proceeds.
    """
    params_dir = os.path.join(os.path.dirname(resume_path), "params")
    env_yaml_path = os.path.join(params_dir, "env.yaml")
    agent_yaml_path = os.path.join(params_dir, "agent.yaml")
    if not (os.path.isfile(env_yaml_path) and os.path.isfile(agent_yaml_path)):
        print(
            f"[WARN] No params/ directory found next to {resume_path}; "
            "skipping checkpoint/config compatibility verification."
        )
        return

    # dump_yaml serializes the config dataclasses with the full dumper, so
    # these files contain !!python/tuple and builtins.slice tags that
    # safe_load cannot construct.  The restricted loader below accepts exactly
    # those data-only tags and rejects every other Python tag, so a modified
    # or foreign params file fails closed instead of executing embedded code.
    # A parse failure is fatal: without the dumped config the interface
    # cannot be verified, so loading must be refused.
    try:
        with open(env_yaml_path) as f:
            old_env = yaml.load(f, Loader=_restricted_yaml_loader()) or {}
        with open(agent_yaml_path) as f:
            old_agent = yaml.load(f, Loader=_restricted_yaml_loader()) or {}
    except (yaml.YAMLError, OSError) as e:
        print(f"[ERROR] Failed to parse checkpoint params next to {resume_path}: {e}")
        print("Refusing to load the checkpoint because its interface cannot be verified.")
        sys.exit(1)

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
            else:
                # Same names/order: same-dimension terms can still change
                # meaning through scale/clip/func/params; compare per field.
                for term in old_terms:
                    _compare_obs_term_fields(old_group, cur_group, group_name, term, issues)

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
                # dict-valued fields (per-joint scale/clip, e.g. {".*": (-100, 100)})
                # must stay comparable through normalization instead of
                # collapsing to None.
                for key in ("scale", "offset", "clip"):
                    old_val = old_term.get(key) if isinstance(old_term, dict) else getattr(old_term, key, None)
                    cur_val = cur_term.get(key) if isinstance(cur_term, dict) else getattr(cur_term, key, None)
                    if _normalize_value(old_val) != _normalize_value(cur_val):
                        issues.append(
                            f"action term {name!r} {key!r} changed: "
                            f"checkpoint {old_val!r}, current {cur_val!r}"
                        )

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

    # --- resolved interface (live env): actual joint order + per-term dims ---
    if env is not None:
        _verify_resolved_interface(env, params_dir, issues)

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


# Interface-relevant fields of an observation term.  ``noise`` is excluded on
# purpose: play_mode() legitimately disables observation noise, and noise
# never changes the network interface.
_OBS_TERM_FIELDS = ("func", "params", "scale", "clip", "history_length", "modifiers")


def _restricted_yaml_loader():
    """YAML loader for checkpoint params files that cannot execute code.

    ``dump_yaml`` serializes config dataclasses with the full dumper, so
    ``params/env.yaml`` / ``params/agent.yaml`` contain ``!!python/tuple`` and
    ``!!python/object/apply:builtins.slice`` tags.  ``yaml.safe_load`` cannot
    construct them, but ``yaml.unsafe_load`` would build arbitrary Python
    objects.  This loader accepts exactly those two data-only tags and rejects
    every other Python tag, so a modified or foreign params file fails closed
    instead of running embedded code.
    """

    class _Loader(yaml.SafeLoader):
        pass

    def _construct_python_tuple(loader, node):
        return tuple(loader.construct_sequence(node, deep=True))

    def _construct_python_slice(loader, node):
        return slice(*loader.construct_sequence(node, deep=True))

    # The whitelist is the registration itself: only these exact tags build
    # anything.  Every other Python tag (any other !!python/object/apply:*,
    # !!python/name:*, !!python/object:*) has no constructor and fails with a
    # ConstructorError, which verify_resume_cfg_compat treats as fatal.
    _Loader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)
    _Loader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:builtins.slice", _construct_python_slice
    )
    return _Loader


def _normalize_value(value):
    """Recursively normalize a config value to plain JSON-ish types.

    Dumped YAML and live configs represent the same logical value differently
    (tuple vs list, int vs float, dataclass instance vs dict), so comparisons
    run on the normalized form.  Dict-valued fields (per-joint action
    scale/clip) stay comparable as dicts instead of collapsing to None.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Number):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: _normalize_value(v) for k, v in sorted(vars(value).items(), key=lambda kv: kv[0])}
    return str(value)


def _func_label(func):
    """Canonical ``module:qualname`` label for a dumped or live obs func."""
    if func is None:
        return None
    if callable(func):
        return f"{getattr(func, '__module__', '')}:{getattr(func, '__qualname__', '')}"
    return str(func)


def _modifier_labels(modifiers):
    """``(func label, params)`` per modifier, for both dumped dicts and live cfgs."""
    if not modifiers:
        return None
    labels = []
    for m in modifiers:
        if isinstance(m, dict):
            labels.append((_func_label(m.get("func")), _normalize_value(m.get("params"))))
        else:
            labels.append(
                (_func_label(getattr(m, "func", None)), _normalize_value(getattr(m, "params", None)))
            )
    return labels


def _term_field_value(group, term_name, field):
    """Read one obs-term field from a dumped group dict or a live ObsGroup.

    Returns None when the field is absent (indistinguishable from an explicit
    null for comparison purposes).
    """
    if isinstance(group, dict):
        term = group.get(term_name)
        return term.get(field) if isinstance(term, dict) else None
    term = getattr(group, term_name, None)
    return getattr(term, field, None)


def _compare_obs_term_fields(old_group, cur_group, group_name, term, issues) -> None:
    """Compare the interface-relevant fields of one obs term (see _OBS_TERM_FIELDS)."""
    for field in _OBS_TERM_FIELDS:
        if field == "func":
            old_val = _func_label(_term_field_value(old_group, term, field))
            cur_val = _func_label(_term_field_value(cur_group, term, field))
        elif field == "modifiers":
            old_val = _modifier_labels(_term_field_value(old_group, term, field))
            cur_val = _modifier_labels(_term_field_value(cur_group, term, field))
        else:
            old_val = _term_field_value(old_group, term, field)
            cur_val = _term_field_value(cur_group, term, field)
        if _normalize_value(old_val) != _normalize_value(cur_val):
            issues.append(
                f"observation {group_name!r}/{term!r} field {field!r} changed: "
                f"checkpoint {_normalize_value(old_val)!r}, current {_normalize_value(cur_val)!r}"
            )


def _resolved_action_joints(robot_joints, term):
    """Resolve an action term's ``_joint_ids`` to joint names, or None.

    None is returned for terms that do not bind to joints (or whose ids are
    unavailable); anything else is mapped back to names through the
    articulation's parsed joint order.
    """
    ids = getattr(term, "_joint_ids", None)
    if ids is None:
        return None
    if isinstance(ids, slice):
        return list(robot_joints[ids])
    if not isinstance(ids, (list, tuple)):
        ids = ids.tolist()
    return [robot_joints[int(i)] for i in ids]


def build_resolved_interface(env):
    """Extract the *resolved* action/observation interface from a live env.

    Config-level checks cannot see through ``joint_names=[".*"]`` regexes or
    per-term observation dimensions, so this captures what the env actually
    resolved: robot joint names/order, the joint names behind each action
    term, and each obs term's func/dim/history per group.  Returns None (and
    the caller falls back to config-level checks) for anything that is not a
    ManagerBasedRLEnv or where extraction fails.
    """
    from isaaclab.envs import ManagerBasedRLEnv

    if not isinstance(env, ManagerBasedRLEnv):
        return None
    try:
        robot = env.scene["robot"]
        robot_joints = list(robot.data.joint_names)

        actions = {}
        for name in env.action_manager.active_terms:
            actions[name] = _resolved_action_joints(robot_joints, env.action_manager._terms[name])

        observations = {}
        for group in env.observation_manager.active_terms:
            observations[group] = {
                term_name: {
                    "func": _func_label(term_cfg.func),
                    "func_dim": int(term_cfg.func(env, **term_cfg.params).shape[-1]),
                    "history_length": int(term_cfg.history_length or 0),
                }
                for term_name, term_cfg in zip(
                    env.observation_manager.active_terms[group],
                    env.observation_manager._group_obs_term_cfgs[group],
                )
            }
        return {"robot_joints": robot_joints, "actions": actions, "observations": observations}
    except Exception:
        return None


def dump_resolved_interface(env, params_dir) -> None:
    """Persist the live-resolved interface to ``params/interface.json``.

    Called by the train entrypoint (rank 0 only) right after the env is
    initialized, so resume checks can compare against the interface the
    weights were actually trained on.  Falls back to config-level checking
    with a warning when extraction fails.
    """
    data = build_resolved_interface(env)
    if data is None:
        print(
            "[WARN] Could not extract the resolved action/observation interface; "
            "resume checks will fall back to config-level comparison only."
        )
        return
    os.makedirs(params_dir, exist_ok=True)
    with open(os.path.join(params_dir, "interface.json"), "w") as f:
        json.dump(data, f, indent=2)


def _verify_resolved_interface(env, params_dir, issues) -> None:
    """Compare the live resolved interface against the checkpoint's interface.json.

    Only runs when the checkpoint has an ``interface.json``; older checkpoints
    keep config-level checks only.
    """
    interface_path = os.path.join(params_dir, "interface.json")
    if not os.path.isfile(interface_path):
        return
    try:
        with open(interface_path) as f:
            old_iface = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        issues.append(f"could not read resolved interface {interface_path}: {e}")
        return
    cur_iface = build_resolved_interface(env)
    if cur_iface is None:
        issues.append(
            "checkpoint has a resolved interface.json but the live interface "
            "could not be extracted; cannot verify resolved joints/observations"
        )
        return

    old_joints = old_iface.get("robot_joints")
    cur_joints = cur_iface.get("robot_joints")
    if _normalize_value(old_joints) != _normalize_value(cur_joints):
        issues.append(
            f"resolved robot joint names/order changed: checkpoint {old_joints!r}, current {cur_joints!r}"
        )

    old_actions = old_iface.get("actions") or {}
    cur_actions = cur_iface.get("actions") or {}
    if set(old_actions) != set(cur_actions):
        issues.append(
            f"action terms changed: checkpoint {sorted(old_actions)!r}, current {sorted(cur_actions)!r}"
        )
    else:
        for name in old_actions:
            if _normalize_value(old_actions[name]) != _normalize_value(cur_actions[name]):
                issues.append(
                    f"action term {name!r} resolved joint names/order changed: "
                    f"checkpoint {old_actions[name]!r}, current {cur_actions[name]!r}"
                )

    old_obs = old_iface.get("observations") or {}
    cur_obs = cur_iface.get("observations") or {}
    for group in dict.fromkeys(list(old_obs) + list(cur_obs)):
        old_terms = old_obs.get(group) or {}
        cur_terms = cur_obs.get(group) or {}
        if set(old_terms) != set(cur_terms):
            issues.append(
                f"observation group {group!r} terms changed: "
                f"checkpoint {sorted(old_terms)!r}, current {sorted(cur_terms)!r}"
            )
            continue
        for term in old_terms:
            if _normalize_value(old_terms[term]) != _normalize_value(cur_terms[term]):
                issues.append(
                    f"observation group {group!r} term {term!r} interface changed: "
                    f"checkpoint {old_terms[term]!r}, current {cur_terms[term]!r}"
                )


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
