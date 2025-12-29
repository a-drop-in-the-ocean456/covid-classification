COVID-19 X光图像分类训练系统使用说明
=====================================

## 项目概述

本项目实现了一个基于ResNet18的COVID-19 X光图像分类系统，使用迁移学习技术对医学图像进行二分类（正常 vs COVID-19）。

## 文件结构

```
医学图像分类/
├── train_covid19.py              # 主训练脚本
├── setup_covid19_data.py         # 示例数据集生成脚本
├── covid19_dataset/              # 数据集目录
│   ├── train/                    # 训练集
│   │   ├── Normal/               # 正常X光图像
│   │   └── COVID/                # COVID-19 X光图像
│   └── val/                      # 验证集
│       ├── Normal/               # 正常验证图像
│       └── COVID/                # COVID-19验证图像
├── covid19_best_model.pth        # 训练好的最佳模型
├── covid19_training_history.png  # 训练历史图表
└── 使用说明.txt                  # 本文件
```

## 环境要求

- Python 3.8+
- PyTorch 1.9.0+
- torchvision 0.10.0+
- matplotlib 3.3.0+
- numpy 1.19.0+
- Pillow 8.0.0+
- tqdm 4.60.0+

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集准备

### 1. 数据集结构要求

数据集必须按照以下结构组织：

```
covid19_dataset/
├── train/
│   ├── Normal/     # 正常X光图像文件
│   └── COVID/      # COVID-19 X光图像文件
└── val/
    ├── Normal/     # 正常验证图像文件
    └── COVID/      # COVID-19验证图像文件
```

### 2. 使用示例数据集

如果还没有真实数据集，可以先使用示例数据进行测试：

```bash
python setup_covid19_data.py
```

这将生成一个包含120张合成图像的示例数据集（100张训练，20张验证）。

### 3. 使用真实数据集

1. 下载COVID-19 X光数据集（如Kaggle的COVID-19 Radiography Database）
2. 按照上述结构整理数据
3. 将数据放入 `covid19_dataset/` 目录

## 训练模型

### 基本训练

```bash
python train_covid19.py
```

### 训练参数

在 `train_covid19.py` 中可以修改以下参数：

- `num_epochs=25` - 训练轮数
- `learning_rate=0.001` - 学习率
- `batch_size=32` - 批次大小

## 训练输出

训练完成后会生成以下文件：

**`covid19_best_model.pth`** - 最佳模型权重文件
   - 包含验证准确率最高的模型参数
   - 可用于后续的预测和部署


## 训练过程说明

### 1. 数据加载
- 自动从 `covid19_dataset/train` 加载训练数据
- 自动从 `covid19_dataset/val` 加载验证数据
- 支持PNG、JPG、JPEG格式图像

### 2. 数据增强
训练时应用以下数据增强技术：
- 图像尺寸调整到224x224
- 随机水平翻转（50%概率）
- 随机旋转（±10度）
- 颜色抖动（亮度和对比度调整）
- 标准化（ImageNet均值和标准差）

### 3. 模型架构
- 使用预训练的ResNet18作为基础模型
- 冻结早期层，只训练最后的全连接层
- 二分类输出（正常 vs COVID-19）

### 4. 训练策略
- 使用Adam优化器
- 学习率0.001
- 交叉熵损失函数
- 自动保存最佳模型（基于验证准确率）

## 性能评估

### 训练指标
- **训练损失**: 反映模型在训练集上的拟合程度
- **训练准确率**: 训练集上的分类准确率
- **验证损失**: 反映模型的泛化能力
- **验证准确率**: 验证集上的分类准确率

### 过拟合检测
通过比较训练和验证指标可以判断是否出现过拟合：
- 如果训练准确率远高于验证准确率，可能存在过拟合
- 可以通过增加数据增强、正则化或早停来缓解

## 使用训练好的模型

训练完成后，可以使用 `covid19_best_model.pth` 进行预测：
```bash
python predict.py
```



