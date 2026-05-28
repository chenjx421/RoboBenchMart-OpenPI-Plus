# 真机数据训练与部署面试讲稿

这份文档用于把 RoboBenchMart 仿真项目自然延展到真机 VLA 训练闭环。它适合面试时解释你理解的真实机器人数据采集、LeRobot 格式转换、OpenPI 训练和云端推理部署流程。

## 1. 真机数据采集

典型硬件包括半人形机器人、双臂或单臂末端夹爪、头部/腕部相机、VR 头显与手柄。采集时由操作者通过 VR 遥操作完成 `抓取-移动-放置` 轨迹，机器人端同步记录多视角 RGB、关节状态、末端状态、夹爪状态和动作指令。

单任务 Pick-and-Place 通常至少需要 50-100 条高质量轨迹，覆盖不同物体位置、姿态、形状和光照。数据质量比数量更关键，尤其要保证轨迹平滑、抓取时机稳定、失败轨迹可标记或剔除。

## 2. 状态-动作一致性

模仿学习的核心是学习 `state -> action` 映射。同一视觉画面、同一机械臂状态、同一语言指令下，不应该出现互相矛盾的 ground-truth 动作。比如机械臂位于物体正上方时，一条数据给出“下探抓取”，另一条数据给出“上抬离开”，模型就会学习到多峰且混乱的目标。

实际采集时，应避免沿完全相同路径原路返回。去程和回程最好在空间上略有区分，减少“相同状态对应不同动作”的冲突。

## 3. 数据格式转换

真机平台原始数据通常包含关节位置、关节速度、夹爪状态、相机图像和任务文本。训练前需要完成：

- 时间戳对齐：保证图像、qpos、action 来自同一控制周期。
- 正运动学计算：由关节位姿计算末端执行器 pose，用于调试或作为额外监督信号。
- LeRobot 格式转换：统一 episode、observation、action、task/prompt 字段。
- 归一化统计：计算 state/action 的 mean、std、q01、q99，保存为 norm stats。

在 OpenPI/RoboBenchMart 项目里，对应关系是：仿真端也要严格检查 `observation/state`、RGB key、action dim 和 norm stats 是否一致。

## 4. OpenPI 训练配置

pi0/pi0.5 训练时常见配置：

```yaml
batch_size: 256
num_train_steps: 30000
ema_decay: 0.999

lr_schedule:
  type: cosine_decay_schedule
  warmup_steps: 10000
  peak_lr: 5.0e-5
  decay_steps: 1000000
  decay_lr: 5.0e-5

optimizer:
  type: adamw
  clip_gradient_norm: 1.0
```

如果资源较少，可以先做 LoRA 或小步数 smoke training，验证数据管线、loss 下降和 checkpoint serving；完整 30k steps 更适合多卡 A100/H100。

## 5. 云端推理与真机部署

部署结构通常是：

- GPU 服务器：加载 OpenPI checkpoint，启动 websocket policy server。
- 真机客户端：采集相机图像、机器人状态和语言指令，通过 socket 发送到服务器。
- 服务器返回 action chunk：真机侧按控制频率执行动作，并做安全限幅、急停和碰撞保护。

这个项目中的 `scripts/check_openpi_rbm_contract.py` 和 `--clip-actions` 就对应真机部署里的两个关键环节：接口契约检查和动作安全约束。

## 6. 面试回答重点

可以重点讲三件事：

1. 数据质量：轨迹平滑、状态动作一致性、失败数据处理，比盲目堆数据更重要。
2. 格式标准化：把真机数据转成 LeRobot，并生成 norm stats，是训练能否稳定的关键。
3. 部署闭环：真机不承担大模型推理，只负责采集观测、执行动作和安全保护，GPU 服务端负责 policy inference。

不要把重点放在“我训了多少步”这种单点表述上。更好的表达是：我理解并能落地从数据采集、格式转换、归一化、训练配置、checkpoint serving 到真机客户端执行的完整闭环。
