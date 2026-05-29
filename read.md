# 上位机/下位机 TCP MIT 协议

## 基本约定

- 传输：TCP 长连接，承载定长二进制帧。
- 连接方向：上位机作为 TCP client，连接下位机 `AM_D02_LOWER_HOST:AM_D02_LOWER_PORT`。
- 帧边界：TCP 是字节流，接收端必须按下列固定帧长收满一帧后再解析；不得假设一次 `recv` 就是一整帧。
- 低延迟：建议双方开启 `TCP_NODELAY`。
- 字节序：little-endian。
- magic：`RMIT`。
- version：`1`。
- 轴数：14，`left=q[0..6]`，`right=q[7..13]`。
- 单位：位置 `rad`，速度 `rad/s`，力矩 `N*m`，时间 `s`。
- 校验：每帧末尾 `uint32 crc32`，覆盖除 CRC 字段外的整帧。

通用帧头为 16 bytes：

| Offset | Type | Name | Description |
|---:|---|---|---|
| 0 | char[4] | magic | 固定 `RMIT` |
| 4 | uint8 | version | 固定 `1` |
| 5 | uint8 | packet_type | `1=command`，`2=feedback` |
| 6 | uint16 | reserved | 固定 `0` |
| 8 | uint32 | sequence | 上位机递增序号 |
| 12 | uint16 | active_arm_mask | bit0=left，bit1=right |
| 14 | uint16 | payload_size | payload 字节数 |

## Command Frame

上位机 -> 下位机，packet type `1`，总长 580 bytes：

```text
header[16]
position_rad[14]              float64
velocity_rad_s[14]            float64
kp[14]                        float64
kd[14]                        float64
feedforward_torque_nm[14]     float64
crc32[4]
```

下位机执行：

```text
tau = kp * (position_rad - q)
    + kd * (velocity_rad_s - qd)
    + feedforward_torque_nm
```

未激活臂的 `kp/kd/feedforward_torque_nm` 为 0；下位机可忽略未激活臂，也可按零增益保持安全状态。

## Feedback Frame

下位机 -> 上位机，packet type `2`，总长 424 bytes：

```text
header[16]
timestamp_s[1]                float64
status_code[1]                int32
motor_status[14]              int32
position_rad[14]              float64
velocity_rad_s[14]            float64
torque_nm[14]                 float64
crc32[4]
```

`status_code=0` 表示正常；负数表示下位机安全错误，上位机收到后发送零增益 MIT 命令并退出。

## 配置项

| 环境变量 | 默认值 | Description |
|---|---:|---|
| `AM_D02_LOWER_HOST` | `192.168.1.10` | 下位机 TCP server IP |
| `AM_D02_LOWER_PORT` | `5005` | 下位机 TCP server 端口 |
| `AM_D02_TCP_CONNECT_TIMEOUT_S` | `1.00` | TCP 建连超时 |
| `AM_D02_TCP_TIMEOUT_S` | `0.10` | 单次 TCP 收帧等待超时 |
| `AM_D02_REAL_FEEDBACK_TIMEOUT_S` | `0.20` | 上位机允许连续无反馈的最长时间 |

## 安全行为

- 上位机启动后必须先收到反馈，再根据 MuJoCo 目标块和 Pinocchio 输出 MIT 命令。
- 目标块尚未初始化时，上位机发送当前位置保持、零增益、零前馈命令。
- 反馈超时超过 `AM_D02_REAL_FEEDBACK_TIMEOUT_S` 后，上位机发送零增益 MIT 命令并退出。
- CRC、长度、magic、version 或 type 错误时，上位机丢弃该帧并触发错误退出。
- TCP 连接失败或断开时，上位机安全退出；如连接仍可用，则发送零增益 MIT 命令。
- Ctrl+C 或 viewer 关闭时，上位机发送最后一帧零增益 MIT 命令后关闭 TCP socket。
