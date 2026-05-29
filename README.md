# AM-DPBSURDF0422 Real UDP Pinocchio MIT

这个分支只保留真实硬件 `real` 模式。上位机使用 MuJoCo viewer 作为双臂目标块 UI，用 Pinocchio 根据目标块位姿做 IK，生成 14 轴 MIT 指令并通过 UDP 网口发送给下位机。

## 快速开始

安装 Python 依赖：

```bash
./scripts/setup_venv.sh
```

启动真机控制：

```bash
./run.sh real left
./run.sh real right
./run.sh real both
```

也可以直接用别名：

```bash
./run.sh real-left
./run.sh real-right
./run.sh real-both
```

## 控制链路

- MuJoCo 只负责显示真实反馈姿态、提供目标块拖拽 UI，不再作为独立 sim/mc 模式运行。
- Pinocchio 根据当前反馈 `q/qd`、目标块位姿和 URDF 模型计算每个激活关节的 `q_des/qd_des`。
- 前馈力矩为 Pinocchio `nonLinearEffects(q, qd)`，即 `G(q) + C(q, qd)`。
- UDP 下发字段固定为 `position_rad`、`velocity_rad_s`、`kp`、`kd`、`feedforward_torque_nm`。
- 下位机负责接收 MIT 数据、执行各关节 PD + 前馈，并回传关节反馈。

## 环境变量

```bash
AM_D02_LOWER_HOST=192.168.1.10
AM_D02_LOWER_PORT=5005
AM_D02_LOCAL_HOST=0.0.0.0
AM_D02_LOCAL_PORT=5006
AM_D02_REAL_CONTROL_HZ=500
AM_D02_UDP_TIMEOUT_S=0.10
AM_D02_REAL_FEEDBACK_TIMEOUT_S=0.20
AM_D02_ENABLE_VIEWER=1
AM_D02_ENABLE_RERUN=0
```

协议细节见根目录 `read.md`。

## 仓库结构

- `python/real/`：real 入口、Pinocchio 控制器、UDP 协议和 UDP transport。
- `python/sim/env.py`、`python/sim/scene.py`：real 模式内部使用的 MuJoCo viewer/场景工具。
- `python/config.py`：14 轴关节、限位、TCP、控制增益和模型路径配置。
- `AM-DPBSURDF0422/`：URDF、mesh 和 ROS 描述文件。
- `tests/`：real-only 启动、Pinocchio 控制输出和 UDP 协议测试。

## 验证

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest \
  tests/test_real_pinocchio_bridge.py \
  tests/test_real_udp_transport.py \
  tests/test_real_udp_runtime.py \
  tests/test_run_sh_modes.py

.venv/bin/python -m compileall python
```
