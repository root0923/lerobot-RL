# MPS 后端与 VQ-BeT 策略详解

## 1. 什么是 MPS 后端 (MPS Backend)？
**MPS** 代表 **Metal Performance Shaders**。

-   **含义**: 它是 PyTorch 专门为 **macOS 设备**（特别是搭载 **Apple Silicon 芯片**，如 M1, M2, M3, M4）提供的硬件加速后端。
-   **作用**: 类似于 NVIDIA 显卡的 `cuda` 后端。它利用 Apple 芯片中的 GPU 进行深度学习计算加速，速度远快于 CPU。
-   **为什么会报错**:
    -   PyTorch 对 MPS 的支持还在不断完善中。
    -   **VQ-BeT 的问题**: 在 `lerobot` 的代码中明确注释了，VQ-BeT 策略使用了一个特殊的算子 `aten::unique_dim`，这个算子目前在 MPS 设备上还没有被 PyTorch 官方完全实现。
    -   **错误信息**: `NotImplementedError: The operator 'aten::unique_dim' is not currently implemented for the MPS device.`

**如何解决**:
如果你在 Mac 上运行 VQ-BeT，你需要强制使用 CPU，或者设置环境变量回退：
```bash
# 临时解决方案（可能会慢）
export PYTORCH_ENABLE_MPS_FALLBACK=1
```
或者在配置中将设备显式设置为 `device="cpu"`。

---

## 2. 什么是 VQ-BeT 策略？
**VQ-BeT** 全称是 **Vector Quantized Behavior Transformer**。

-   **论文**: "Behavior Generation with Latent Actions" (Seungjae Lee et al., 2024)
-   **核心思想**:
    1.  **行为生成 (Behavior Generation)**: 它不是简单地预测下一个动作，而是生成一系列复杂的行为。
    2.  **潜在动作 (Latent Actions)**: 机器人动作通常是连续的、高维的。VQ-BeT 使用 **VQ-VAE (Vector Quantized Variational Autoencoder)** 将这些连续动作压缩成离散的“代码书” (Codebook) 索引。
        -   例如：它不直接预测“向前移动 0.123 米”，而是预测“执行动作类别 #42”。
    3.  **Transformer**: 使用 GPT 风格的 Transformer 模型来预测这些离散的动作代码。
    4.  **多模态分布**: 它可以很好地处理多模态动作分布（即针对同一个情况，可能有多种正确的操作方式），这是传统回归方法（如 MSE Loss）做不到的。

-   **在 LeRobot 中的实现**:
    -   代码位置: [`src/lerobot/policies/vqbet/modeling_vqbet.py`](src/lerobot/policies/vqbet/modeling_vqbet.py)
    -   它结合了 VQ-VAE（用于离散化动作）和 GPT（用于序列预测），是一种非常先进的模仿学习策略。

### 总结
-   **MPS**: 苹果电脑的 GPU 加速模式。
-   **VQ-BeT**: 一种把动作变成“词语”来预测的高级机器人控制算法，但在 MPS 上目前有兼容性问题。
