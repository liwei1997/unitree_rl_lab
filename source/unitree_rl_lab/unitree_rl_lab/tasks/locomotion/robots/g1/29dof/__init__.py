import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Velocity-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# Direct-workflow variant: bypass Reward/Obs/Termination managers.
# Same MDP semantics as the Manager version above, just no per-term Python
# dispatch on the hot path.  See:
#   source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/direct/velocity_base_env.py
# for the env class, and ./velocity_direct_env_cfg.py for cfg specifics.
# ---------------------------------------------------------------------------

gym.register(
    id="Unitree-G1-29dof-Velocity-Flat-Direct",
    entry_point="unitree_rl_lab.tasks.locomotion.direct:UnitreeVelocityDirectEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_direct_env_cfg:G1VelocityDirectEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# Direct-Warp variant: kernel-based reward / obs / termination / reset path
# captured into CUDA Graph.  Same MDP semantics as the Manager / Direct
# versions above.  Symmetric AC (actor + critic both read ``obs["policy"]``).
# ---------------------------------------------------------------------------

gym.register(
    id="Unitree-G1-29dof-Velocity-Flat-Direct-Warp",
    entry_point="unitree_rl_lab.tasks.locomotion.direct:G1VelocityWarpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_warp_env_cfg:G1VelocityWarpEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)
