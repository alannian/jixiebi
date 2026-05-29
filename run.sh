#!/bin/bash
# AM-DPBSURDF0422 real-only TCP Pinocchio launcher.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PRINT_BLUE() { echo -e "\033[34m$1\033[0m"; }
PRINT_GREEN() { echo -e "\033[32m$1\033[0m"; }
PRINT_RED() { echo -e "\033[31m$1\033[0m"; }

PYTHON_BIN=${AM_D02_PYTHON:-}
PROJECT_VENV=${AM_D02_VENV_DIR:-.venv}

select_python() {
    if [ -n "$PYTHON_BIN" ]; then
        if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
            PYTHON_BIN=$(command -v "$PYTHON_BIN")
        elif [ ! -x "$PYTHON_BIN" ]; then
            PRINT_RED "错误: AM_D02_PYTHON 指向的解释器不可执行: $PYTHON_BIN"
            exit 1
        fi
        return
    fi

    if [ -x "$PROJECT_VENV/bin/python" ]; then
        PYTHON_BIN="$PROJECT_VENV/bin/python"
        return
    fi

    if [ -d "$PROJECT_VENV" ] && [ ! -x "$PROJECT_VENV/bin/python" ]; then
        PRINT_RED "错误: 检测到 $PROJECT_VENV，但其中没有可执行的 bin/python。"
        PRINT_RED "请删除后重建: rm -rf $PROJECT_VENV && ./scripts/setup_venv.sh"
        exit 1
    fi

    PRINT_RED "错误: 未找到当前项目虚拟环境: $PROJECT_VENV"
    PRINT_RED "请先运行: ./scripts/setup_venv.sh"
    PRINT_RED "或者显式指定: AM_D02_PYTHON=/path/to/python ./run.sh real left"
    exit 1
}

show_real_menu() {
    echo "=========================================================="
    echo "        AM-DPBSURDF0422 Real TCP Pinocchio 模式"
    echo "=========================================================="
    echo "请选择真机控制对象："
    echo "  1) left  - 左臂 7 轴"
    echo "  2) right - 右臂 7 轴"
    echo "  3) both  - 双臂 14 轴"
    echo "  q) 退出"
    echo "----------------------------------------------------------"
}

select_real_arm_from_menu() {
    local choice
    while true; do
        show_real_menu
        read -r -p "输入数字选择 Real 模式: " choice
        case "$choice" in
            1)
                REAL_ARM="left"
                break
                ;;
            2)
                REAL_ARM="right"
                break
                ;;
            3)
                REAL_ARM="both"
                break
                ;;
            q|Q)
                echo "已退出。"
                exit 0
                ;;
            *)
                PRINT_RED "无效选择: $choice"
                ;;
        esac
    done
}

MODE=${1:-real}
REAL_ARM=${AM_D02_REAL_ARM:-}
if [ -n "${1:-}" ]; then
    shift 2>/dev/null || true
fi

case "$MODE" in
    real)
        ;;
    real-left)
        MODE="real"
        REAL_ARM="left"
        ;;
    real-right)
        MODE="real"
        REAL_ARM="right"
        ;;
    real-both)
        MODE="real"
        REAL_ARM="both"
        ;;
    left|right|both)
        REAL_ARM="$MODE"
        MODE="real"
        ;;
    *)
        PRINT_RED "错误: 未知模式 '$MODE'。当前只支持: real left|right|both。"
        exit 1
        ;;
esac

case "${1:-}" in
    left|right|both)
        REAL_ARM="$1"
        shift 2>/dev/null || true
        ;;
esac

if [ -z "$REAL_ARM" ]; then
    select_real_arm_from_menu
fi

case "$REAL_ARM" in
    left|right|both)
        ;;
    *)
        PRINT_RED "错误: 未知 Real 控制对象 '$REAL_ARM'。请使用 left、right 或 both。"
        exit 1
        ;;
esac

APP_ARGS=("$@")
select_python

: "${AM_D02_ENABLE_VIEWER:=1}"
: "${AM_D02_ENABLE_RERUN:=0}"
: "${AM_D02_LOWER_HOST:=192.168.1.10}"
: "${AM_D02_LOWER_PORT:=5005}"
: "${AM_D02_TCP_TIMEOUT_S:=0.10}"
: "${AM_D02_TCP_CONNECT_TIMEOUT_S:=1.00}"
: "${AM_D02_REAL_CONTROL_HZ:=500}"
export AM_D02_ENABLE_VIEWER
export AM_D02_ENABLE_RERUN
export AM_D02_LOWER_HOST
export AM_D02_LOWER_PORT
export AM_D02_TCP_TIMEOUT_S
export AM_D02_TCP_CONNECT_TIMEOUT_S
export AM_D02_REAL_CONTROL_HZ

echo "=========================================================="
echo "    AM-DPBSURDF0422 Real TCP Pinocchio MIT 控制系统       "
echo "=========================================================="
PRINT_BLUE "[System] Python 解释器: $PYTHON_BIN"
PRINT_BLUE "[Config] lower=${AM_D02_LOWER_HOST}:${AM_D02_LOWER_PORT} tcp_timeout=${AM_D02_TCP_TIMEOUT_S}s connect_timeout=${AM_D02_TCP_CONNECT_TIMEOUT_S}s hz=${AM_D02_REAL_CONTROL_HZ}"
PRINT_GREEN "[Start] 启动 Real ${REAL_ARM} 控制回路..."
echo "----------------------------------------------------------"
"$PYTHON_BIN" python/main.py --arm "$REAL_ARM" "${APP_ARGS[@]}"
