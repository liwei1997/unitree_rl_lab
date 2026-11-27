#!/usr/bin/env bash

# Unitree RL Lab launcher for the repository-local uv environment.
# Python is always taken from: <repo>/.venv/bin/python

export UNITREE_RL_LAB_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
python_exe="${UNITREE_RL_LAB_PATH}/.venv/bin/python"

_ut_require_python() {
    if [[ ! -x "${python_exe}" ]]; then
        echo "[Error] Unitree RL Lab .venv Python not found: ${python_exe}" >&2
        echo "        Create the environment in this repository with uv first." >&2
        return 1
    fi

    if ! "${python_exe}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
        echo "[Error] Unitree RL Lab requires Python >= 3.12." >&2
        echo "        Interpreter: ${python_exe}" >&2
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

    if [[ -d "${ISAACLAB_PATH}/source/isaaclab" ]]; then
        export PYTHONPATH="${ISAACLAB_PATH}/source/isaaclab${PYTHONPATH:+:${PYTHONPATH}}"
    fi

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
        env_site_packages="$("${python_exe}" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"

        if [[ -n "${env_site_packages}" ]]; then
            export PYTHONPATH="${env_site_packages}${PYTHONPATH:+:${PYTHONPATH}}"
        fi
    fi

    return 0
}

_ut_run_python() {
    _ut_require_python || return 1
    _ut_setup_isaaclab_runtime || return 1
    "${python_exe}" "$@"
}

_ut_install() {
    _ut_require_python || return 1

    if ! command -v uv >/dev/null 2>&1; then
        echo "[Error] uv was not found in PATH." >&2
        return 1
    fi

    if git lfs version >/dev/null 2>&1; then
        git lfs install || echo "[Warning] git lfs install failed; continuing." >&2
    else
        echo "[Warning] git-lfs is not installed; skipping git lfs install." >&2
    fi

    uv pip install --python "${python_exe}" \
        -e "${UNITREE_RL_LAB_PATH}/source/unitree_rl_lab" || return $?

    echo "[INFO] Installed unitree_rl_lab into: ${python_exe}"
}

# Bash completion for task names.
# Source this file from ~/.bashrc to enable it.
_ut_rl_lab_python_argcomplete_wrapper() {
    local IFS=$'\013'
    local SUPPRESS_SPACE=0

    if compopt +o nospace 2>/dev/null; then
        SUPPRESS_SPACE=1
    fi

    [[ -x "${python_exe}" ]] || return 0

    COMPREPLY=( $(IFS="${IFS}" \
        COMP_LINE="${COMP_LINE}" \
        COMP_POINT="${COMP_POINT}" \
        COMP_TYPE="${COMP_TYPE}" \
        _ARGCOMPLETE=1 \
        _ARGCOMPLETE_SUPPRESS_SPACE="${SUPPRESS_SPACE}" \
        "${python_exe}" "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" \
        8>&1 9>&2 1>/dev/null 2>/dev/null) )
}

if [[ -n "${BASH_VERSION:-}" ]] && declare -F complete >/dev/null 2>&1; then
    complete -o nospace -F _ut_rl_lab_python_argcomplete_wrapper "./unitree_rl_lab.sh"
    complete -o nospace -F _ut_rl_lab_python_argcomplete_wrapper "unitree_rl_lab.sh"
fi

_ut_usage() {
    cat <<'USAGE'
Usage: ./unitree_rl_lab.sh <command> [arguments]

Commands:
  -i, --install   Install Unitree RL Lab into this repository's .venv
  -l, --list      List available Unitree environments
  -t, --train     Train headless (visualizer: none)
  -p, --play      Play with the Kit visualizer
  -n, --newton    Train headless with the Newton physics preset
  -h, --help      Show this help

Python interpreter:
  <unitree_rl_lab repository>/.venv/bin/python

Optional runtime configuration:
  Set ISAACLAB_PATH to the Isaac Lab 3.0 source directory if its source
  tree or local _isaac_sim runtime setup must be added to the environment.
USAGE
}

_ut_unknown_command() {
    echo "[Error] Unknown command: $1" >&2
    _ut_usage >&2
    return 2
}

case "${1:-}" in
    -i|--install)
        _ut_install
        ;;

    -l|--list)
        shift
        _ut_run_python "${UNITREE_RL_LAB_PATH}/scripts/list_envs.py" "$@"
        ;;

    -p|--play)
        shift
        _ut_run_python "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/play.py" --viz kit "$@"
        ;;

    -t|--train)
        shift
        _ut_run_python "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" --viz none "$@"
        ;;

    -n|--newton)
        shift
        _ut_run_python "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" --viz none "$@" presets=newton
        ;;

    -h|--help)
        _ut_usage
        ;;

    "")
        # Sourcing from ~/.bashrc only defines paths and completion.
        if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
            _ut_usage
        fi
        ;;

    *)
        _ut_unknown_command "$1"
        ;;
esac
