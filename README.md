# 基于 STM32 的轻量化 Transformer 模型端侧部署与算子实现

把一个无线信号四分类模型从 PyTorch 移植到两款 STM32。项目覆盖模型训练、PC 单样本推理、C 算子实现和板端验证，重点解决 **20 KiB SRAM 如何容纳一次需要 64 KiB 得分矩阵的注意力计算**。

| 模型规模 | 8 dB 离线评测 | 单头得分缓冲 | H743 上板验证 |
| :---: | :---: | :---: | :---: |
| **8,644** 个参数 | **96.38%** · 4,000 个样本 | **64 KiB → 512 B** | **16QAM** · 与 PC 分类一致 |

[模型训练](训练/) → [PC 推理](PC推理/) → [STM32H743 片上 RAM](transformer-h743-片上RAM/) / [STM32F103 外部 Flash](F103C8T6_Flash-有位置编码/)

## 01　训练与轻量化

每个样本包含 128 对 I/Q 采样点。训练阶段分别实现了 [Softmax 注意力](训练/68%20transformer-IQ信号.py) 和 [ReLU 注意力](训练/69.transformer-IQ-Relu-train.py)，完成样本分组、训练与验证、权重保存和混淆矩阵分析。部署版本使用单层编码器，对缩放点积应用 ReLU，再对 V 加权求和。

```mermaid
flowchart TB
    A["I/Q 序列 · 128 × 2"] --> B["线性投影 + 正弦位置编码 · 128 × 32"]
    B --> C["多头自注意力 · 4 头 × 8 维"]
    C --> D["残差相加 + LayerNorm"]
    B -->|残差| D
    D --> E["前馈网络 · 32 → 64 → 32"]
    E --> F["残差相加 + LayerNorm"]
    D -->|残差| F
    F --> G["时间维均值池化 · 32 维"]
    G --> H["全连接分类 · 16QAM / 4ASK / 8PSK / QPSK"]
    classDef io fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef op fill:#eef2ff,stroke:#6366f1,color:#312e81
    classDef norm fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,H io
    class B,C,E,G op
    class D,F norm
```

| 模型设计 | 基准模型 | 轻量化模型 |
| --- | ---: | ---: |
| 编码器层数 | 2 | 1 |
| 隐藏维度 / 注意力头数 | 64 / 8 | 32 / 4 |
| 可训练参数量 | 66,884 | **8,644（减少 87.1%）** |
| PyTorch 模型文件 | 272 KB | **16 KB（量化实验）** |

16 KB 是量化实验中的模型文件大小。两套 STM32 工程均使用 FP32 算子，固件还包含代码、权重和运行时数据。

<details>
<summary>查看逐层输出形状与参数统计</summary>

<img src=".github/images/model-summary.png" width="525" alt="单层 Transformer 的逐层参数统计，共 8644 个可训练参数">

</details>

### 不同信噪比下的识别效果

| Transformer、CNN 与 ResNet 准确率对比 | 8 dB 四分类混淆矩阵 |
| :---: | :---: |
| ![模型准确率随信噪比变化](.github/images/accuracy-snr.png) | ![8 dB 下各类样本各 1000 个的混淆矩阵](.github/images/confusion-8db.png) |

在 8 dB 下，每类各 1,000 个样本，共正确识别 **3,855 / 4,000**。4ASK 全部识别正确。8PSK 的召回率最低，为 **90.7%**，其中 88 个样本被判为 16QAM，占全部 145 次误判的 **60.7%**。这些指标来自离线模型评测。

## 02　PC 推理与 C 算子移植

先在 PC 上加载权重和单条 I/Q 样本，记录输入形状、编码器输出和四类分数。再把模型参数整理为 [C 权重数组](transformer-h743-片上RAM/Transformer/Inc/transformerparams.h)，逐层实现前向计算。下表沿用 PC 端的维度表示，板端按单样本执行。

| 阶段 | 张量形状变化 | C 端实现 |
| --- | --- | --- |
| 输入投影与位置编码 | `1 × 128 × 2 → 1 × 128 × 32` | [线性映射、缩放及位置编码叠加](transformer-h743-片上RAM/USER/main.c) |
| 多头自注意力 | `128 × 32 → 4 × 128 × 8 → 128 × 32` | [Q/K/V 投影、分头、缩放点积、加权与拼接](transformer-h743-片上RAM/Transformer/scr/transformer.c) |
| 残差与前馈网络 | `128 × 32 → 128 × 64 → 128 × 32` | [组织两次残差连接](transformer-h743-片上RAM/Transformer/scr/Encoderblock.c)、[层归一化](transformer-h743-片上RAM/Transformer/scr/addnorm.c)、[前馈计算](transformer-h743-片上RAM/Transformer/scr/FFN.c) |
| 分类输出 | `128 × 32 → 1 × 32 → 1 × 4` | [沿时间维求均值、全连接映射、选取最大分数](transformer-h743-片上RAM/Transformer/scr/transformer_net.c) |

## 03　两套 STM32 部署方案

| 实现 | STM32H743IIT6 | STM32F103C8T6 |
| --- | --- | --- |
| 处理器 | Cortex-M7 · 480 MHz | Cortex-M3 · 72 MHz |
| 片上 SRAM | 约 1 MB | 20 KiB |
| 数据组织 | 固件内置参数，RAM 保存中间矩阵 | SPI Flash 保存参数和中间张量，SRAM 暂存当前行 |
| 注意力得分 | [整矩阵计算](transformer-h743-片上RAM/Transformer/scr/transformer.c#L114-L177) | [逐行计算与写回](F103C8T6_Flash-有位置编码/transformer/Src/transformer.c#L171-L232) |
| 单头得分缓冲 | 128 × 128 × 4 B = **64 KiB** | 128 × 4 B = **512 B** |

### H743 上板验证

板上屏幕依次打印位置编码、四个注意力头、两次残差归一化、前馈网络和最终分类结果。将 PC 的四类分数与实板显示值并排比较，可以看到两次演示都选择了类别 0，分数存在小幅差异。

| 推理记录 | 16QAM | 4ASK | 8PSK | QPSK | 预测 |
| --- | ---: | ---: | ---: | ---: | --- |
| PC · PyTorch | **6.5267** | −3.2039 | −2.1487 | −3.2327 | 16QAM |
| H743 · C | **6.519184** | −3.199962 | −2.145823 | −3.228750 | 16QAM |

<p align="center"><img src=".github/images/h743-inference.jpg" width="520" alt="STM32H743 开发板实拍，屏幕显示四个注意力头的执行过程和 16QAM 分类结果"></p>

照片记录的是单样本功能验证。屏幕显示 1,331 ms，现有 [计时代码](transformer-h743-片上RAM/USER/main.c#L83-L97) 包含固定偏移，因此不将该读数作为纯推理延迟。

### F103 在 20 KiB SRAM 下如何计算注意力

F103 连一个头的完整得分矩阵都放不下。工程先为 Q、K、V、位置编码和各层输出划分 [Flash 地址区间](F103C8T6_Flash-有位置编码/transformer/Src/transformer_net.c)，再把计算拆成三步。

1. 读入当前头的一行 Q，依次读取 128 个 K 向量，计算缩放点积。
2. 在 128 个浮点数的缓冲区中执行 ReLU，分批读取 V 并累加出 8 维输出。
3. 将结果写入对应头的拼接位置，复用同一缓冲区处理下一行，最后执行输出投影。

这使单头 `scores` 缓冲降至原来的 **1/128**，同时增加了 SPI 读写次数。

## 04　多平台部署性能对比

| 部署平台 | 处理器架构 | 主频 | 内部资源 | 外部扩展 | 单次推理耗时 |
| --- | --- | ---: | --- | --- | ---: |
| 服务器 | x86 | 2.9 GHz | 16 GB DRAM | 无 | **4 ms** |
| 树莓派 3B | ARM Cortex-A53 | 1.2 GHz | 32 GB SD 卡、1 GB LPDDR2 | 无 | **180 ms** |
| STM32H743IIT6 | ARM Cortex-M7 | 480 MHz | 2 MB Flash、1 MB SRAM | 无 | **1.33 s** |
| STM32F103ZET6 | ARM Cortex-M3 | 72 MHz | 512 KB Flash、64 KB SRAM | 外扩 SRAM | **6.62 s** |

表中耗时为原实验记录。H743 的计时包含固定偏移，1.33 s 仅供参考。6.62 s 对应外扩 SRAM 的 STM32F103ZET6，仓库中的 STM32F103C8T6 工程使用外部 SPI Flash。

<details>
<summary>运行条件与实验配置</summary>

- Python 脚本保留原实验路径，需准备 I/Q 数据与匹配的权重。[Softmax 推理](PC推理/117_IQ推理_单个数据_softmax.py) 和 [ReLU 推理](PC推理/118_IQ推理.py) 均采用 1 层、4 头、隐藏维度 32、前馈中间维度 64。训练脚本的默认配置不同，加载权重前需核对。ReLU 示例末尾含固定样本文字，请以 `predicted_class` 为准。
- 两份 Keil 工程分别依赖 STM32CubeF1 和正点原子阿波罗 STM32H7 配套驱动。F103 运行前需按地址表写入外部 Flash 样本与权重。

</details>
