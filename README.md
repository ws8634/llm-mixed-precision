# 大模型混合精度训练 FP16/FP32 实现

基于 PyTorch AMP 实现混合精度训练流程，包含自动半精度前向计算与梯度缩放，降低显存占用并提升训练吞吐量。

## 核心特性

- **自动混合精度**: AMP 自动类型转换
- **梯度缩放**: GradScaler 防止下溢
- **显存优化**: FP16 参数存储与计算
- **吞吐量提升**: Tensor Core 加速利用

## 适用场景

- 大模型显存受限训练
- 训练速度优化
- 多卡分布式训练
- 消费级 GPU 训练

---

## 环境依赖与能力边界

### 依赖

- Python >= 3.8
- PyTorch >= 2.0.0 (`pip install torch`)

### 能力边界

| 功能 | CUDA (GPU) | CPU |
|------|-----------|-----|
| **AMP (FP16/FP32 混合)** | ✓ 支持 | ✗ 不支持（自动回退到 FP32） |
| **GradScaler** | ✓ 支持 | ✗ 不支持 |
| **显存统计** | ✓ 支持 | ✗ 不支持（显示 N/A） |
| **对比实验 (--compare)** | ✓ 支持 | ✗ 不支持（明确退出并提示） |

**关键说明**：
- PyTorch 的 `torch.cuda.amp` 模块**仅支持 CUDA 设备**
- 在 CPU 环境下，代码会：
  - 自动禁用 AMP，走纯 FP32 路径
  - 忽略显存相关统计
  - 若使用 `--compare` 则明确退出并给出替代建议

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行训练

```bash
# 基础 AMP 训练 (默认 MLP 模型)
python main.py

# 使用 Transformer 模型
python main.py --model transformer

# 纯 FP32 训练 (禁用 AMP)
python main.py --no-amp

# 运行对比实验 (AMP vs FP32，对比显存和耗时)
python main.py --compare
```

### 常用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `mlp` | 模型类型: `mlp` 或 `transformer` |
| `--batch-size` | `64` | 批次大小 |
| `--steps` | `100` | 训练步数 |
| `--lr` | `1e-3` | 学习率 |
| `--no-amp` | - | 禁用 AMP，使用纯 FP32 |
| `--compare` | - | 运行 AMP vs FP32 对比实验 |
| `--grad-clip` | `1.0` | 梯度裁剪阈值 |
| `--seed` | `42` | 随机种子 |

---

## 项目结构

```
.
├── README.md           # 本文档
├── requirements.txt    # 依赖
├── main.py             # 入口脚本
├── models.py           # 模型定义 (MLP, Transformer)
├── data.py             # 合成数据加载器
└── trainer.py          # 训练器 (AMP + GradScaler)
```

---

## 关键实现要点

### AMP 训练流程

```
autocast 前向 → 缩放损失 → 反向传播 → 反缩放梯度(可选裁剪) → scaler.step() → scaler.update()
```

详见 `trainer.py:train_step_mlp` 中的注释说明。

### GradScaler 作用

FP16 的数值范围有限，容易发生梯度下溢。GradScaler 通过：
1. 前向/反向传播时缩放损失
2. 优化器更新前反缩放梯度
3. 自动调整缩放因子

有效防止训练不稳定。

---

## 预期输出

运行 `python main.py` 后，你将看到：
- 每 10 步打印一次 Loss、准确率、耗时、显存
- 最终汇总平均指标
- Loss 应呈现下降趋势（训练有效）

运行 `python main.py --compare` 将看到：
- AMP 与 FP32 的逐步骤对比
- 最终汇总加速比和显存节省百分比
