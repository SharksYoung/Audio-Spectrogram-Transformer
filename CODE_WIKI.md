# Audio Spectrogram Transformer (AST) Code Wiki

## 1. 项目概述

Audio Spectrogram Transformer (AST) 是一个基于纯注意力机制的音频分类模型，由 MIT 研究团队开发。该项目将 Vision Transformer (ViT) 架构应用于音频频谱图，实现了多种音频分类任务的最佳性能。

### 主要特性
- 首个完全基于注意力机制的音频分类模型
- 支持可变长度输入
- 在 AudioSet、ESC-50、Speech Commands 等基准测试上达到了最佳性能
- 提供预训练模型支持，可直接用于下游任务
- 支持多种数据增强技术（Mixup、SpecAugment 等）

### 项目引用
如果使用本项目，请引用以下论文：
```
@inproceedings{gong21b_interspeech,
  author={Yuan Gong and Yu-An Chung and James Glass},
  title={{AST: Audio Spectrogram Transformer}},
  year=2021,
  booktitle={Proc. Interspeech 2021},
  pages={571--575},
  doi={10.21437/Interspeech.2021-698}
}
```

---

## 2. 项目结构

```
ast/
├── colab/                  # Google Colab 演示笔记本
│   ├── AST_Inference_Demo.ipynb
│   └── torchaudio_SpecMasking_1_1.ipynb
├── egs/                    # 实验配置和脚本
│   ├── audioset/          # AudioSet 数据集实验
│   ├── esc50/             # ESC-50 数据集实验
│   ├── shipsear/          # Shipsear 数据集实验
│   └── speechcommands/    # Speech Commands 数据集实验
├── pretrained_models/      # 预训练模型存放目录
│   ├── README.md
│   └── load_pretrained_model.py
├── src/                    # 源代码目录
│   ├── models/            # 模型定义
│   │   ├── __init__.py
│   │   └── ast_models.py  # AST 模型核心实现
│   ├── utilities/         # 工具函数
│   │   ├── __init__.py
│   │   ├── stats.py       # 统计和评估函数
│   │   └── util.py        # 通用工具函数
│   ├── dataloader.py      # 数据加载器
│   ├── dataloader_eval.py
│   ├── demo.py
│   ├── get_norm_stats.py  # 获取归一化统计信息
│   ├── run.py             # 训练入口脚本
│   └── traintest.py       # 训练和测试逻辑
├── requirement.txt         # 项目依赖
├── README.md              # 项目说明文档
├── LICENSE                # 许可证
└── ast.png                # 项目图标
```

---

## 3. 核心模块详解

### 3.1 AST 模型实现 - [ast_models.py](file:///workspace/src/models/ast_models.py)

#### 主要类

##### `PatchEmbed`
重写的图像嵌入层，用于将音频频谱图转换为patch序列。
- 重写了 `timm` 库中的 `PatchEmbed` 以适应音频输入
- 支持自定义的 patch 大小和步长

##### `ASTModel`
核心的 Audio Spectrogram Transformer 模型类。

**主要参数：**
- `label_dim`: 标签维度，即分类数量（AudioSet: 527, ESC-50: 50, Speech Commands: 35）
- `fstride`: 频率维度上的 patch 切分步长
- `tstride`: 时间维度上的 patch 切分步长
- `input_fdim`: 输入频谱图的频率 bin 数量
- `input_tdim`: 输入频谱图的时间帧数量
- `imagenet_pretrain`: 是否使用 ImageNet 预训练模型
- `audioset_pretrain`: 是否使用 AudioSet 预训练模型
- `model_size`: 模型大小（tiny224, small224, base224, base384）

**核心方法：**
- `get_shape(fstride, tstride, input_fdim, input_tdim)`: 计算经过卷积后的 feature map 形状
- `forward(x)`: 前向传播，输入频谱图，返回分类结果

**模型架构流程：**
1. 将输入频谱图转换为 4D 张量 (batch, channel, freq, time)
2. 使用卷积将频谱图切分为 patch 序列
3. 添加分类 token 和蒸馏 token
4. 添加位置嵌入
5. 通过多个 Transformer 编码器层
6. 聚合分类 token 和蒸馏 token 的输出
7. 通过 MLP 头进行最终分类

### 3.2 数据加载器 - [dataloader.py](file:///workspace/src/dataloader.py)

#### 主要函数

##### `make_index_dict(label_csv)`
从 CSV 文件构建标签索引字典。

##### `make_name_dict(label_csv)`
从 CSV 文件构建标签名称字典。

##### `preemphasis(signal, coeff=0.97)`
对信号进行预加重处理。

#### 主要类

##### `AudiosetDataset`
音频数据集管理类，继承自 `torch.utils.data.Dataset`。

**主要功能：**
- 从 JSON 文件加载音频数据
- 将音频波形转换为 Mel 频谱图
- 支持多种数据增强：
  - Mixup: 混合两个样本
  - SpecAugment: 频率和时间掩码
  - 噪声增强
- 数据归一化

**核心方法：**
- `_wav2fbank(filename, filename2=None)`: 将波形转换为 Mel 频谱图
- `__getitem__(index)`: 获取单个样本
- `__len__()`: 返回数据集大小

### 3.3 训练和测试 - [traintest.py](file:///workspace/src/traintest.py)

#### 主要函数

##### `train(audio_model, train_loader, test_loader, args)`
主训练函数。

**功能：**
- 初始化优化器（Adam）
- 设置学习率调度器（MultiStepLR）
- 训练循环
- 定期验证
- 保存最佳模型
- 支持权重平均（Weight Averaging）
- 使用混合精度训练（AMP）

**训练流程：**
1. 初始化统计记录器
2. 设置优化器和学习率调度器
3. 训练循环：
   - 前向传播
   - 计算损失
   - 反向传播
   - 更新参数
4. 定期验证
5. 保存检查点
6. 权重平均（可选）

##### `validate(audio_model, val_loader, args, epoch)`
验证函数。

**功能：**
- 在验证集上评估模型
- 计算预测结果
- 保存预测值

##### `validate_ensemble(args, epoch)`
集成验证函数，用于集成多个 epoch 的预测结果。

##### `validate_wa(audio_model, val_loader, args, start_epoch, end_epoch)`
权重平均验证函数，用于平均多个 epoch 的模型参数。

### 3.4 训练入口 - [run.py](file:///workspace/src/run.py)

训练脚本的主入口，负责：
- 解析命令行参数
- 配置数据加载器
- 初始化模型
- 启动训练
- 评估最终结果

**主要参数：**
- 数据相关：`--data-train`, `--data-val`, `--data-eval`, `--label-csv`
- 模型相关：`--model`, `--fstride`, `--tstride`, `--imagenet_pretrain`, `--audioset_pretrain`
- 训练相关：`--lr`, `--batch-size`, `--n-epochs`, `--warmup`, `--lrscheduler_*`
- 数据增强：`--freqm`, `--timem`, `--mixup`, `--noise`
- 其他：`--exp-dir`, `--wa`, `--wa_start`, `--wa_end`

### 3.5 工具函数

#### [util.py](file:///workspace/src/utilities/util.py)
- `AverageMeter`: 计算和存储平均值和当前值
- `calc_recalls`: 计算召回率
- `compute_matchmap_similarity_matrix`: 计算匹配图相似度矩阵
- `adjust_learning_rate`: 调整学习率

#### [stats.py](file:///workspace/src/utilities/stats.py)
- `d_prime(auc)`: 从 AUC 计算 d-prime
- `calculate_stats(output, target)`: 计算各种统计指标，包括 mAP、AUC、准确率等

---

## 4. 依赖关系

### 主要依赖
- **PyTorch**: 深度学习框架
- **torchaudio**: 音频处理库
- **timm (0.4.5)**: 提供 Vision Transformer 实现
- **numpy**: 数值计算
- **scikit-learn**: 评估指标
- **scipy**: 科学计算
- **wget**: 下载预训练模型

### 完整依赖列表
见 [requirement.txt](file:///workspace/requirement.txt)

---

## 5. 运行方式

### 5.1 环境设置

```bash
# 克隆仓库
cd ast/

# 创建虚拟环境
python3 -m venv venvast
source venvast/bin/activate

# 安装依赖
pip install -r requirement.txt
```

### 5.2 快速测试

```python
import os
import torch
from models import ASTModel

# 设置预训练模型目录
os.environ['TORCH_HOME'] = '../pretrained_models'

# 创建模型
ast_mdl = ASTModel(label_dim=527, input_tdim=100, imagenet_pretrain=True)

# 测试前向传播
test_input = torch.rand([10, 100, 128])  # (batch, time, freq)
test_output = ast_mdl(test_input)
print(test_output.shape)  # 应输出 (10, 527)
```

### 5.3 ESC-50 训练

```bash
cd ast/egs/esc50
./run_esc.sh
```

### 5.4 Speech Commands 训练

```bash
cd ast/egs/speechcommands
./run_sc.sh
```

### 5.5 AudioSet 训练

AudioSet 需要先准备数据：
1. 下载 AudioSet 音频
2. 准备数据 JSON 文件
3. 生成权重文件
4. 运行训练

```bash
cd ast/egs/audioset
python gen_weight_file.py ./data/datafiles/train_data.json
./run.sh
```

### 5.6 使用预训练模型

```python
# 使用 AudioSet 预训练模型
ast_mdl = ASTModel(label_dim=50, input_tdim=512, imagenet_pretrain=True, audioset_pretrain=True)
```

---

## 6. 关键参数说明

### 模型参数
- **fstride/tstride**: patch 切分步长，16 表示无重叠，10 表示有重叠（推荐）
- **model_size**: 模型大小，base384 通常是最佳选择
- **imagenet_pretrain**: 建议始终设置为 True
- **audioset_pretrain**: 在下游任务上微调时建议设置为 True

### 训练参数
- **lr**: 学习率，AST 通常需要比 CNN 更小的学习率
- **batch-size**: 批次大小
- **n-epochs**: 训练轮数
- **warmup**: 是否使用学习率预热

### 数据增强参数
- **freqm**: SpecAugment 频率掩码最大长度
- **timem**: SpecAugment 时间掩码最大长度
- **mixup**: Mixup 比例，0-1 之间

---

## 7. 数据集配置

### 7.1 AudioSet
- 类别数：527
- 音频长度：1024 帧（约 10 秒）
- 归一化均值：-4.2677，标准差：4.5690
- 评估指标：mAP
- 损失函数：BCEWithLogitsLoss

### 7.2 ESC-50
- 类别数：50
- 音频长度：512 帧（约 5 秒）
- 归一化均值：-6.6268，标准差：5.3585
- 评估指标：准确率
- 损失函数：CrossEntropyLoss

### 7.3 Speech Commands
- 类别数：35
- 音频长度：128 帧（约 1 秒）
- 归一化均值：-6.8460，标准差：5.5655
- 评估指标：准确率
- 损失函数：BCEWithLogitsLoss

---

## 8. 性能结果

| 数据集 | mAP/准确率 |
|--------|------------|
| AudioSet (full) | 0.459 (mAP) |
| ESC-50 | 95.75% |
| Speech Commands V2 | 98.12% |

---

## 9. 预训练模型

项目提供以下预训练模型：

1. **Full AudioSet (10/10 stride, weight averaged)**: 0.459 mAP
2. **Full AudioSet (10/10 stride, no weight averaging)**: 0.450 mAP
3. **Speech Commands V2**: 98.12% 准确率

下载地址见 [pretrained_models/README.md](file:///workspace/pretrained_models/README.md)

---

## 10. 适应新数据集

要在新数据集上使用 AST，需要：

1. 准备数据 JSON 文件，格式参考 `egs/audioset/data/datafiles/`
2. 创建标签索引 CSV 文件
3. 计算数据集的归一化均值和标准差（可选，可使用 AudioSet 的值）
4. 修改 `egs/your_dataset/run.sh` 中的参数
5. 运行训练

关键参数设置：
- `audio_length`: 音频长度（帧数）
- `dataset_mean`, `dataset_std`: 归一化统计值
- `metrics`: 评估指标（acc 或 mAP）
- `loss`: 损失函数（CE 或 BCE）
- `freqm`, `timem`: SpecAugment 掩码长度
- `lr`, `lrscheduler_*`: 学习率相关参数

---

## 11. 常见问题

### Q: 如何调整输入音频长度？
A: 修改 `input_tdim` 参数，模型会自动调整位置嵌入。

### Q: 如何使用自己的预训练权重？
A: 加载权重后调用 `audio_model.load_state_dict()`。

### Q: 模型不收敛怎么办？
A: 尝试：
- 减小学习率（AST 通常需要较小的学习率）
- 调整数据增强参数
- 检查数据归一化是否正确

---

## 12. 联系方式

如有问题，请提交 Issue 或联系作者：
- Yuan Gong: thp29@drexel.edu

---

*最后更新：2024年*
