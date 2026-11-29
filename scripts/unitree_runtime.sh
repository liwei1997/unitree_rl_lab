# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Shared runtime setup for Unitree RL Lab.
#
# Sourced by unitree_rl_lab.sh (normal launches) and by its bash completion
# helper.  Sourcing this file must be side-effect free apart from defining
# functions: it is safe to source repeatedly, including from subshells.
#
# Required: UNITREE_RL_LAB_PATH must be set by the caller.

ut_python_exe="${UNITREE_RL_LAB_PATH}/.venv/bin/python"

_ut_require_python() {
    if [[ ! -x "${ut_python_exe}" ]]; then
        echo "[Error] Unitree RL Lab .venv Python not found: ${ut_python_exe}" >&2
        echo "        Create the environment in this repository with uv first." >&2
        return 1
    fi

    if ! "${ut_python_exe}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
        echo "[Error] Unitree RL Lab requires Python >= 3.12." >&2
        echo "        Interpreter: ${ut_python_exe}" >&2
        return 1
    fi

    return 0
}

# Isaac Lab 3.0 runtime environment setup.
_ut_setup_isaaclab_runtime() {
    export RESOURCE_NAME="${RESOURCE_NAME:-IsaacSim}"

    if [[ -z "${ISAACLAB_PATH:-}" ]]; then
        return 0
    fi

    if [[ ! -d "${ISAACLAB_PATH}" ]]; then
        echo "[Error] ISAACLAB_PATH does not exist: ${ISAACLAB_PATH}" >&2
        return 1
    fi

    # Note: ISAACLAB_PATH only provides the Isaac Sim *runtime* paths below.
    # All Isaac Lab Python packages (isaaclab, isaaclab_rl, isaaclab_tasks,
    # isaaclab_physx, isaaclab_newton, ...) must be installed into this
    # repository's .venv (e.g. `uv pip install -e ${ISAACLAB_PATH}/source/isaaclab`).
    # Deliberately NOT adding ${ISAACLAB_PATH}/source/* to PYTHONPATH: if that
    # tree's version differs from the editable install in .venv, mixing the two
    # can silently produce a hybrid environment that still "starts".

    local isaac_sim_dir="${ISAACLAB_PATH}/_isaac_sim"

    # Downloaded Isaac Sim binary requires a venv created
    # from its bundled Python.
    if [[ -d "${isaac_sim_dir}" && ! -f "${isaac_sim_dir}/.isaaclab_source_build" ]]; then
        local sim_root venv_home

        sim_root="$(readlink -f "${isaac_sim_dir}" 2>/dev/null || true)"
        venv_home="$(sed -n 's/^[[:space:]]*home[[:space:]]*=[[:space:]]*//p' \
            "${UNITREE_RL_LAB_PATH}/.venv/pyvenv.cfg" 2>/dev/null | head -n 1)"
        venv_home="$(readlink -f "${venv_home}" 2>/dev/null || true)"

        if [[ -z "${sim_root}" || -z "${venv_home}" ]]; then
            echo "[Error] Could not verify the Python base used by Unitree .venv." >&2
            echo "        Check ${UNITREE_RL_LAB_PATH}/.venv/pyvenv.cfg" >&2
            return 1
        fi

        case "${venv_home}" in
            "${sim_root}"|"${sim_root}"/*)
                ;;
            *)
                echo "[Error] This Isaac Sim binary requires the Unitree .venv to be created from its bundled Python." >&2
                echo "        Expected Python under: ${isaac_sim_dir}/kit/python/bin/" >&2
                echo "        Recreate .venv with uv venv --python <bundled-python> .venv" >&2
                return 1
                ;;
        esac
    fi

    if [[ -f "${isaac_sim_dir}/setup_conda_env.sh" ]]; then
        # Despite its name, this script exports Isaac Sim runtime paths.
        # shellcheck disable=SC1091
        source "${isaac_sim_dir}/setup_conda_env.sh" >/dev/null 2>&1 || {
            echo "[Error] Failed to source ${isaac_sim_dir}/setup_conda_env.sh" >&2
            return 1
        }

    elif [[ -f "${isaac_sim_dir}/setup_python_env.sh" ]]; then
        export ISAAC_PATH="${isaac_sim_dir}"
        export CARB_APP_PATH="${ISAAC_PATH}/kit"
        export EXP_PATH="${ISAAC_PATH}/apps"

        # shellcheck disable=SC1091
        source "${isaac_sim_dir}/setup_python_env.sh" >/dev/null 2>&1 || {
            echo "[Error] Failed to source ${isaac_sim_dir}/setup_python_env.sh" >&2
            return 1
        }

        # Keep the active .venv packages ahead of Kit pip_prebundle.
        local env_site_packages
        env_site_packages="$("${ut_python_exe}" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"

        if [[ -n "${env_site_packages}" ]]; then
            export PYTHONPATH="${env_site_packages}${PYTHONPATH:+:${PYTHONPATH}}"
        fi
    fi

    return 0
}

# Run python from the repository root in a subshell: log paths written by the
# entrypoints (logs/rsl_rl/...) are relative to the cwd, so starting train and
# play from different directories must still land in the same log tree.  The
# subshell keeps the caller's own working directory unchanged.
