# 基于 STM32 的轻量化 Transformer 模型端侧部署与算子实现

一张 128 × 128 的 FP32 注意力得分矩阵需要 **64 KiB**，超过了 STM32F103C8T6 的 20 KiB SRAM。这个项目用同一个四分类任务，展示如何在两种内存条件下用 C 实现 Transformer 前向推理。

- **STM32H743** 在片上 RAM 中保留完整的单头得分矩阵，用于展示各算子的输入、输出与调用关系。
- **STM32F103** 将权重和中间张量放在外部 SPI Flash，逐行计算注意力，单头得分缓冲只需 **512 B**。代价是需要反复访问 Flash。

[运行 PC 示例](#运行-pc-示例) · [查看 F103 逐行实现](firmware/stm32f103/transformer/Src/transformer.c) · [查看 H743 矩阵实现](firmware/stm32h743/Transformer/scr/transformer.c)

## 两种部署方式

| 对比项 | STM32F103C8T6 | STM32H743IITx |
| --- | --- | --- |
| 数据组织 | 通过 SPI 读写外部 W25Q，SRAM 保存当前行及临时数据 | 权重与样本编译进固件，在 RAM 中分配中间矩阵 |
| 注意力计算 | 依次读取 Q、K 和 V，算完一行即写回 | 按头计算完整得分矩阵，再与 V 相乘 |
| 单头得分数据 | 128 × 4 B = **512 B** | 128 × 128 × 4 B = **64 KiB** |
| 推理入口 | [transformer_net.c](firmware/stm32f103/transformer/Src/transformer_net.c) | [transformer_net.c](firmware/stm32h743/Transformer/scr/transformer_net.c) |
| Keil 工程 | [F103C8T6_Flash.uvprojx](firmware/stm32f103/MDK-ARM/F103C8T6_Flash.uvprojx) | [TIMER.uvprojx](firmware/stm32h743/USER/TIMER.uvprojx) |

上表只计算单个头的 `scores` 浮点数据。整网峰值还取决于 Q/K/V、输出缓冲、行指针、堆栈和驱动占用。

## 模型与算子

应用场景为无线信号自动调制识别。每个样本包含 128 对 I/Q 采样点，输出类别依次为 `0 16QAM`、`1 4ASK`、`2 8PSK`、`3 QPSK`。

```mermaid
flowchart TB
    A["I/Q 采样 · 128 × 2"] --> B["线性投影 + 正弦位置编码 · 128 × 32"]
    B --> C["多头自注意力 · 4 头 × 8 维"]
    C --> D["残差连接 + LayerNorm"]
    B --> D
    D --> E["前馈网络 · 32 → 64 → 32"]
    E --> F["残差连接 + LayerNorm"]
    D --> F
    F --> G["时间维均值池化 → 全连接 → 4 类"]
```

两个 MCU 工程都使用单层编码器。注意力分支对缩放后的点积应用 **ReLU**，直接用结果对 V 加权。该分支的权重没有按行归一化，与标准 Softmax 注意力的数值行为不同。

| 算子 | F103 | H743 |
| --- | --- | --- |
| 位置编码 | [Flash 分行读写](firmware/stm32f103/transformer/Src/position_encoding.c) | [RAM 生成与释放](firmware/stm32h743/Transformer/scr/position_encoding.c) |
| 编码器 | [串联各阶段的 Flash 地址](firmware/stm32f103/transformer/Src/Encoderblock.c) | [管理中间矩阵](firmware/stm32h743/Transformer/scr/Encoderblock.c) |
| 前馈网络 | [FFN.c](firmware/stm32f103/transformer/Src/FFN.c) | [FFN.c](firmware/stm32h743/Transformer/scr/FFN.c) |
| 残差与层归一化 | [addnorm.c](firmware/stm32f103/transformer/Src/addnorm.c) | [addnorm.c](firmware/stm32h743/Transformer/scr/addnorm.c) |

## 运行 PC 示例

准备 Python 3 和 GCC，在仓库根目录执行以下命令。此示例无需安装 PyTorch、Keil 或开发板驱动。

```bash
python tools/run_demo.py
```

[示例入口](tools/host_demo.c) 复用 H743 的 C 算子、[模型参数](firmware/stm32h743/Transformer/Inc/transformerparams.h) 和 [input_3 样本](firmware/stm32h743/Transformer/Inc/imgdata.h)。脚本编译并运行程序，校验末行输出。

```text
input_3: class=0 (16QAM)
```

该检查覆盖单个样本的前向推理。它无法衡量数据集准确率，也没有执行 SPI、定时器或其他板级代码。

## 准备板端工程

使用 Keil MDK 和 Arm Compiler 5。根据目标芯片安装对应的设备包，按需运行下列命令之一。请将示例路径替换为本地 SDK 或板级支持包的根目录。

```powershell
python tools/prepare_board.py f103 "D:\SDK\STM32Cube_FW_F1_V1.8.6"
python tools/prepare_board.py h743 "D:\BSP\Apollo_H743"
```

[导入脚本](tools/prepare_board.py) 复制本地依赖并检查工程中的文件引用。它会拒绝覆盖内容不同的文件。第三方驱动和板级支持包需自行从原厂或授权渠道取得，沿用各自的许可条款。

### STM32F103

1. 工程引用 STM32CubeF1 的 `Drivers/`、Keil STM32F1xx_DFP 2.2.0 和 ARM CMSIS Core。可通过 [CubeMX 配置](firmware/stm32f103/F103C8T6_Flash.ioc) 核对外设。
2. 对照 [SPI 驱动](firmware/stm32f103/Core/Src/spi.c) 连接 W25Q，使用 SPI1 和 PA4 片选。运行前备份 Flash，确认低地址工作区可擦写，并按 [地址定义](firmware/stm32f103/transformer/Src/transformer_net.c) 预先写入样本和参数。默认样本位于 `0x400800`，Q 投影权重从 `0x404000` 开始。
3. 打开 F103 工程编译。仓库未附外部 Flash 整片镜像，仅烧录 MCU 固件无法完成分类。

### STM32H743

1. 工程引用 Keil STM32H7xx_DFP 2.7.0，基于正点原子 ALIENTEK 阿波罗 STM32H7 HAL 定时器例程。依赖目录为 `CORE/`、`SYSTEM/`、`HARDWARE/`、`HALLIB/` 和 `USER/` 下的芯片头文件。
2. 核对 TIM3 驱动是否提供 `TIM3_Init`、`Start_TIM3`、`Stop_TIM3`、`Get_TIM3_Counter` 和 `TIM3_Handler`。使用原版例程时可能需要适配这些接口。
3. 打开 H743 工程编译。板端通过 115200 波特率串口输出分类结果。[main.c](firmware/stm32h743/USER/main.c) 的实验计时公式含固定的 1200 ms 偏移，串口时间不能直接作为推理延迟基准。

### 构建验证

| 环境 | 验证结果 |
| --- | --- |
| PC · GCC C99 | 内置样本输出 `class=0 (16QAM)` |
| STM32F103 · Arm Compiler 5.06u7 命令行 | 30 个 C 文件及启动汇编编译、链接通过，生成 AXF |
| STM32H743 · Keil MDK / Arm Compiler 5.06u7 | 生成 HEX，0 个错误，3 个浮点隐式转换警告 |

两个固件均使用本地配套依赖构建。本次发布未重新烧录或进行实板性能测量。

## Python 实验

[python/](python/) 保留训练和推理实验，依赖 PyTorch、d2l、torchsummary、NumPy、pandas、Matplotlib 和 scikit-learn。以该目录为工作目录，数据与 PyTorch 检查点需自行准备。

| 脚本 | 隐藏维度 / 层数 / 头数 / FFN 中间维度 | 输入 |
| --- | --- | --- |
| [train_relu.py](python/train_relu.py) | 32 / 1 / 8 / 128 | `data/total.txt` 和 `data/label.txt` |
| [train_softmax.py](python/train_softmax.py) | 64 / 2 / 8 / 128 | 同上 |
| [infer_relu.py](python/infer_relu.py) | 32 / 1 / 4 / 64 | `data/sample.txt` 和 `checkpoints/infer_relu.pth` |
| [infer_softmax.py](python/infer_softmax.py) | 32 / 1 / 4 / 64 | `data/sample.txt` 和 `checkpoints/infer_softmax.pth` |

I/Q 文件每行包含两个以空格分隔的浮点数，连续 128 行构成一个样本。标签文件每行一个整数。训练脚本与推理脚本的默认模型配置不同，复用权重前需统一网络维度、注意力形式和类别顺序。
