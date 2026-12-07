# Loss-State-Driven Asymmetric Bidirectional Gradient Adjustment

**基于 Loss 状态的三阶段非对称双向梯度调节插件，以及配套的 Loss-Variance 自适应学习率控制器。**

本仓库包含两个相互配合、但职责独立的 PyTorch 组件：

1. `LossStateBidirectionalPlugin`：根据训练阶段和 Epoch 级原始 BCE 统计量，在 Stage 2 对 Batch 内每个样本施加非对称双向梯度调节。
2. `LossVarianceLRScheduler`：根据阶段切换、Epoch 平均 Loss 和 Loss 方差变化，更新优化器学习率。

> 当前仓库是研究代码/实验实现。发布前请结合自己的任务完成超参数选择、对照实验和稳定性验证；不要仅凭 README 中的默认参数推断其适用于所有数据集。

## 目录结构

```text
loss-state-bidirectional/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── src/
│   └── loss_state_bidirectional/
│       ├── __init__.py
│       ├── plugin.py
│       └── lr_controller.py
├── examples/
│   └── train_loop_example.py
└── tests/
    └── test_smoke.py
```

## 1. 梯度调节插件

### 三阶段流程

- **Stage 1：** 使用标准 BCE，记录每个样本的原始 BCE，监测 Epoch 平均 Loss。
- **Stage 2：** 根据上一已完成 Epoch 的原始 BCE 平均值计算阈值，并对当前 Batch 中每个样本分别计算梯度调节权重。
- **Stage 3：** 关闭梯度调节，恢复标准 BCE。

Stage 1 满足 `mean_loss <= l_on` 且稳定性条件时累计 `on_streak`；达到 `k_on` 后进入 Stage 2。Stage 2 满足 `mean_loss <= l_off` 且 `variance <= v_off` 时累计 `off_streak`；达到 `k_off` 后进入 Stage 3。Stage 3 不会自动重新进入 Stage 2。

### Stage 2 权重

当前 Epoch 使用的阈值在上一 Epoch 结束时更新：

\[
T_e = \max\left(\frac{\overline L_{e-1}}{2}, T_{\min}\right)
\]

其中 `min_threshold` 对应 \(T_{\min}\)，默认值为 `0.1`。

对 Batch 中第 \(i\) 个样本，记原始 BCE 为 \(L_i\)：

低于阈值时：

\[
w_{\mathrm{low},i}=\frac{T_e-L_i}{T_e},\quad L_i<T_e
\]

高于阈值时：

\[
x_i=\frac{L_i-T_e}{T_e},\qquad
w_{\mathrm{high},i}=2\left(1-e^{-kx_i}\right),\quad L_i>T_e
\]

恰好等于阈值时权重为 0。代码将权重 `detach`，通过代理项构造自定义反向梯度：

- 低于阈值：代理项为 \(w_{\mathrm{low},i}(T_e-L_i)\)，反向梯度系数为 \(-w_{\mathrm{low},i}\)。
- 高于阈值：代理项为 \(w_{\mathrm{high},i}L_i\)，反向梯度系数为 \(+w_{\mathrm{high},i}\)。

因此，Stage 2 返回的是用于实现指定梯度规则的**代理 Loss**，不应将其数值当作原始 BCE。插件内部统计和返回的 Epoch 指标仍是原始 BCE。

## 2. 学习率控制器

`LossVarianceLRScheduler` 不计算 Loss，也不修改模型梯度，只更新 `optimizer.param_groups[*]["lr"]`。

| 阶段 | 学习率策略 |
|---|---|
| Stage 1 | 初始 `1e-4`；每个完成的 Epoch 乘以 `0.9`，下限 `1e-6` |
| 进入 Stage 2 | 学习率重置为 `3e-5` |
| Stage 2 | 根据 EMA 平滑后的相对 Loss / 方差变化选择乘数 `gamma`：双降 `1.00`、Loss 降而方差升 `0.95`、Loss 升而方差降 `0.90`、双升 `0.80`；下限 `3e-7` |
| 进入 Stage 3 | 学习率重置为 `1e-5`，之后保持固定 |

## 3. 安装

需要 Python 3.9+ 和 PyTorch 1.10+。在仓库根目录执行：

```bash
pip install -e .
```

也可以安装依赖：

```bash
pip install -r requirements.txt
```

## 4. 接入训练循环

```python
import torch
from loss_state_bidirectional import (
    LossStateBidirectionalPlugin,
    LossVarianceLRScheduler,
)

# 以下 l_on / delta_on / l_off / v_off 是示例占位配置，
# 请根据训练集验证结果和实验方案设置，不要直接照搬。
plugin = LossStateBidirectionalPlugin(
    l_on=0.30,
    delta_on=0.01,
    k_on=2,
    l_off=0.20,
    v_off=0.01,
    k_off=2,
    k=5.0,
    min_threshold=0.1,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
lr_scheduler = LossVarianceLRScheduler(optimizer)

for epoch in range(num_epochs):
    model.train()
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = plugin(logits, labels)
        loss.backward()
        # 按当前插件设计，直接 optimizer.step()；不额外调用梯度裁剪接口。
        optimizer.step()

    # 每个 Epoch 必须调用一次，并且必须在 scheduler.step() 之前调用。
    stats = plugin.end_epoch()
    lr_info = lr_scheduler.step(
        optimizer=optimizer,
        stage=stats["stage_for_next_epoch"],
        transition=stats["transition"],
        mean_loss=stats["raw_bce_mean"],
        variance=stats["raw_bce_variance"],
    )

    print(
        f"epoch={stats['epoch']} "
        f"stage={stats['stage_for_next_epoch']} "
        f"raw_bce={stats['raw_bce_mean']:.6f} "
        f"threshold={stats['next_epoch_threshold']} "
        f"lr={lr_info['lr']:.8g}"
    )
```

说明：上述参数只是演示构造和调用方式的示例值，并非经过某一数据集验证的推荐超参数。模型输出和标签需要能够对应到**每个样本一个 BCE**；如果模型输出是多帧或 Patch 级结果，请先按照任务的标签规则聚合到视频/样本级，再传给插件。

## 5. 保存与恢复

建议在 Epoch 边界保存 checkpoint：

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "plugin": plugin.state_dict(),
    "lr_scheduler": lr_scheduler.state_dict(),
    "epoch": epoch,
}, "checkpoint.pth")
```

恢复时：

```python
checkpoint = torch.load("checkpoint.pth", map_location=device)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
plugin.load_state_dict(checkpoint["plugin"])
lr_scheduler.load_state_dict(checkpoint["lr_scheduler"], optimizer=optimizer)
```

`plugin` 的阶段、阈值和连续触发计数通过模块的 `state_dict()` 保存。当前 Epoch 的临时累计统计量不会保存，因此建议在 `end_epoch()` 之后保存。

## 6. 重要实现说明与限制

- 统计的是原始、逐样本 BCE；Epoch 均值和方差按样本数累计，不是简单地对各 Batch 均值再平均。
- `min_threshold=0.1` 是实际阈值下限。当上一 Epoch 平均 Loss 较小时，阈值会由 `0.1` 主导，而不再等于平均 Loss 的一半。可通过初始化参数调整，但应在实验中明确记录。
- Stage 1 中若还没有上一 Epoch 均值，代码将稳定性条件视为满足；因此当 `k_on=1` 时，首个 Epoch 也可能触发 Stage 2（前提是 `mean_loss <= l_on`）。
- 插件按当前进程/设备记录 Epoch 统计；尚未实现 DDP 多进程统计量同步。分布式训练时需要额外实现跨进程汇总和状态同步。
- 插件本身不执行梯度裁剪。高侧样本权重小于 2，但这并不等于整个模型的梯度范数必然有界。
- 学习率控制器应在 `plugin.end_epoch()` 之后调用，并使用返回的 `stage_for_next_epoch` 与 `transition`。
- 在公开发布前，建议报告随机种子、数据划分、阈值参数、`k`、学习率策略以及与 BCE / Flooding / iFlood / SoftAD 等基线的对照结果。

## 7. 运行基础测试

```bash
python -m pytest
```

## Citation

如果你在研究工作中使用此代码，请引用你正式发表或公开的论文/技术报告。当前仓库尚未绑定正式论文引用信息。
