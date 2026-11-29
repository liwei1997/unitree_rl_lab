#!/usr/bin/env bash

# Unitree RL Lab launcher for the repository-local uv environment.
# Python is always taken from: <repo>/.venv/bin/python

export UNITREE_RL_LAB_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"

# Python interpreter + Isaac Sim runtime setup live in scripts/unitree_runtime.sh
# so that bash completion (below) can reuse the exact same environment.
source "${UNITREE_RL_LAB_PATH}/scripts/unitree_runtime.sh"
# Keep the historical name for callers/aliases.
python_exe="${ut_python_exe}"

_ut_run_python() (
    cd "${UNITREE_RL_LAB_PATH}" || exit 1
    _ut_require_python || exit 1
    _ut_setup_isaaclab_runtime || exit 1
    exec "${python_exe}" "$@"
)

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

    if [[ -z "${ISAACLAB_PATH:-}" ]]; then
        # No Isaac Lab runtime to set up; complete directly.
        local -a run=( "${python_exe}" "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" )
    else
        # Reproduce the runtime environment that _ut_run_python sets up (Isaac
        # Sim paths, PYTHONPATH) in a throwaway subshell, otherwise `--task`
        # completion can fail even though the real launch works.  The
        # interactive shell itself is not modified.
        local -a run=( bash -c '
            export UNITREE_RL_LAB_PATH="$0"
            source "${UNITREE_RL_LAB_PATH}/scripts/unitree_runtime.sh" >/dev/null 2>&1 || exit 1
            _ut_setup_isaaclab_runtime >/dev/null 2>&1 || exit 1
            exec "${ut_python_exe}" "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py"
        ' "${UNITREE_RL_LAB_PATH}" )
    fi

    # Capture the completion run's stderr: argcomplete itself is quiet, so any
    # error output means the task scan failed and would otherwise stay hidden.
    local err_file
    err_file="$(mktemp 2>/dev/null || true)"

    COMPREPLY=( $(IFS="${IFS}" \
        COMP_LINE="${COMP_LINE}" \
        COMP_POINT="${COMP_POINT}" \
        COMP_TYPE="${COMP_TYPE}" \
        _ARGCOMPLETE=1 \
        _ARGCOMPLETE_SUPPRESS_SPACE="${SUPPRESS_SPACE}" \
        "${run[@]}" \
        8>&1 9>&2 1>/dev/null 2>"${err_file:-/dev/null}") )

    if [[ ${#COMPREPLY[@]} -eq 0 && -n "${err_file}" && -s "${err_file}" ]]; then
        # Show the failure on the terminal without disturbing line editing.
        {
            echo "[unitree_rl_lab] task completion failed; recent error output:"
            tail -n 5 "${err_file}"
        } >/dev/tty 2>/dev/null || true
    fi
    [[ -n "${err_file}" ]] && rm -f "${err_file}"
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
  -t, --train     Train (headless by default; use --video to record)
  -p, --play      Play with the Kit visualizer
  -h, --help      Show this help

Extra arguments are passed through to the Python entrypoint, including Hydra
overrides. To train with the Newton physics preset:

  ./unitree_rl_lab.sh -t --task Unitree-Go2-Velocity-Flat presets=newton

Python interpreter:
  <unitree_rl_lab repository>/.venv/bin/python

Optional runtime configuration:
  Set ISAACLAB_PATH to the Isaac Lab 3.0 source directory to pick up its
  local _isaac_sim runtime setup.  ISAACLAB_PATH only provides runtime paths;
  all Isaac Lab Python packages must be installed into this repository's
  .venv (they are not injected into PYTHONPATH).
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
        # No forced --viz: 3.0 is headless by default, but an explicit
        # `--viz none` would make the official `--video` recording path
        # (pre_launch_video_config) refuse to run with no other video source.
        _ut_run_python "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" "$@"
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
