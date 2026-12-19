![ResNet18 测试准确率 96.69%，验证准确率第 9 轮最高](assets/validation.svg)

# 基于 ResNet18 的植物叶片病害识别系统

[![自动测试](https://github.com/LateYu/ResNet18-Plant-Disease-Classification/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/LateYu/ResNet18-Plant-Disease-Classification/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-C53940)

用 PyTorch 和 ResNet18 识别 PlantVillage 数据集中的 38 种作物与叶片状态组合，涵盖健康叶片和多种病害。上传一张叶片照片，即可在 Streamlit 页面查看模型预测的前 5 个类别及其分数。

仓库提供[训练好的模型](checkpoints/best_model.pth)和[评估结果](results/)。**运行识别界面无需下载数据集或重新训练。**

[识别案例](#识别案例) · [快速开始](#快速开始) · [九课学习路线](#九课学习路线) · [模型结构](#模型结构) · [实验结果](#实验结果) · [重新训练](#重新训练与评估) · [常见问题](docs/09-常见问题.md)

## 识别案例

**模型给出 97% 以上的分数，结果就一定可靠吗？** 下面两张测试图的真实标签都是番茄早疫病。使用仓库权重分别推理，一张识别正确，另一张却以很高的分数被误判。

**识别正确 · 番茄早疫病（99.82%）**

![番茄早疫病叶片和 Streamlit 显示的前五名预测结果](assets/recognition.png)

**高分误判 · 番茄二斑叶螨危害（97.52%）**

![番茄早疫病被误判为二斑叶螨危害，正确类别排在第二名](assets/mistake.png)

第二张图片中，正确类别「番茄早疫病」仅获得 1.12% 的分数。Softmax 分数未经置信度校准，不能直接当作诊断正确的概率。

截图来自本项目的 Streamlit 界面。两张叶片原图来自 [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)，可直接下载[正确案例](images/tomato_early_blight.jpg)和[误判案例](images/tomato_misclassified.jpg)复现结果。

## 快速开始

建议使用 Python 3.10 或 3.11。在终端中克隆项目并创建虚拟环境。

```bash
git clone https://github.com/LateYu/ResNet18-Plant-Disease-Classification.git
cd ResNet18-Plant-Disease-Classification
python -m venv .venv
```

macOS 和 Linux 可用 `python3` 替代 `python`。根据系统选择激活命令。

| 环境 | 命令 |
| --- | --- |
| macOS / Linux | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

安装依赖并启动应用。

```bash
python -m pip install -r requirements.txt
python check_project.py
python -m streamlit run app.py
```

打开终端显示的本地地址。在「叶片识别」页上传 JPG、JPEG 或 PNG 图片，在「模型评估」页查看训练曲线、混淆矩阵和分类报告。

### 试用示例图片

[images 目录](images/)提供 6 张测试图片。点击缩略图查看原图，也可以在网页中上传这些文件。下表标注的是真实类别。

| 健康苹果叶 | 玉米普通锈病 | 葡萄黑腐病 |
| :---: | :---: | :---: |
| [![健康苹果叶](images/apple_healthy.jpg)](images/apple_healthy.jpg) | [![玉米普通锈病](images/corn_rust.jpg)](images/corn_rust.jpg) | [![葡萄黑腐病](images/grape_black_rot.jpg)](images/grape_black_rot.jpg) |
| **马铃薯晚疫病** | **番茄早疫病 · 正确案例** | **番茄早疫病 · 误判案例** |
| [![马铃薯晚疫病](images/potato_late_blight.jpg)](images/potato_late_blight.jpg) | [![番茄早疫病正确案例](images/tomato_early_blight.jpg)](images/tomato_early_blight.jpg) | [![番茄早疫病误判案例](images/tomato_misclassified.jpg)](images/tomato_misclassified.jpg) |

在项目根目录任选一条命令查看前五名预测结果。

```bash
python predict.py
python predict.py images/corn_rust.jpg
python predict.py images/tomato_misclassified.jpg
```

不传路径时，程序优先读取 `images/test.jpg`，该文件不存在时使用 `images/tomato_early_blight.jpg`。也可以传入自己的照片路径。图片来源、原始文件名和许可见[样例说明](images/README.md)。

### 离线自检与权重

安装依赖后，`python check_project.py` 使用合成图检查模型加载和推理流程，无需联网。原始[模型权重](https://github.com/LateYu/ResNet18-Plant-Disease-Classification/raw/refs/heads/main/checkpoints/best_model.pth)的 SHA-256 为 `52318fd4b21f236f88d0cf192e2e64950e95f9a82d5254fc92f59fb1f6a90f64`。重新训练后校验值会改变。

## 九课学习路线

| 课次 | 讲义 | 学习任务 |
| --- | --- | --- |
| 1 | [环境配置](docs/01-环境配置.md) | 运行第一次自检 |
| 2 | [认识PlantVillage](docs/02-认识PlantVillage.md) | 读懂类别和数据划分 |
| 3 | [图像预处理](docs/03-图像预处理.md) | 从照片到张量 |
| 4 | [残差与迁移学习](docs/04-残差与迁移学习.md) | 为什么只训练最后一层 |
| 5 | [模型训练](docs/05-模型训练.md) | 跟踪一次参数更新 |
| 6 | [模型评估](docs/06-模型评估.md) | 从总体准确率追到具体错误 |
| 7 | [图片预测](docs/07-图片预测.md) | 理解前五名分数 |
| 8 | [优化与测试](docs/08-优化与测试.md) | 设计一次可比较的实验 |
| 9 | [常见问题](docs/09-常见问题.md) | 排查运行问题 |

## 模型结构

![ResNet18 迁移学习流程，绿色区域冻结骨干网络，橙色区域训练全连接层](assets/resnet18.svg)

| 阶段 | 单张图片的输出形状 | 作用 |
| --- | --- | --- |
| 输入 | 3 × 224 × 224 | RGB 缩放与标准化 |
| 卷积与最大池化 | 64 × 56 × 56 | 提取局部特征 |
| 四组残差块 | 64 × 56 × 56 → 128 × 28 × 28 → 256 × 14 × 14 → 512 × 7 × 7 | 提取多尺度特征 |
| 全局平均池化与展平 | 512 | 汇总各通道信息 |
| 全连接层 | 38 | 为每个类别输出一个分数 |

模型共 11,196,006 个参数。训练时仅更新最后一层的 19,494 个参数，约占总数的 0.17%。与[上一个从零搭建 CNN 的垃圾分类项目](https://github.com/LateYu/CNN-Garbage-Classification)相比，本项目重点练习如何复用已有特征。

## 实验结果

以下数据来自仓库中的[训练记录](results/history.json)和[测试报告](results/classification_report.txt)。

| 指标 | 结果 |
| --- | ---: |
| 最佳验证准确率 | 96.94%（第 9 轮） |
| 测试集图片数 | 5,446 |
| 测试准确率 | 96.69% |
| 宏平均 F1 | 0.96 |

| 准确率 | 损失 |
| --- | --- |
| ![训练与验证准确率](results/accuracy_curve.png) | ![训练与验证损失](results/loss_curve.png) |

查看[混淆矩阵](results/confusion_matrix.png)可了解哪些类别容易混淆。行表示真实类别，列表示预测类别。

### 哪些类别容易混淆？

用随附权重复测，5,446 张图片中有 180 张误判。以下是出现次数最多的三个误判方向。

| 真实类别 | 被预测为 | 图片数 |
| --- | --- | ---: |
| 番茄靶斑病 | 番茄二斑叶螨危害 | 17 |
| 玉米灰斑病 | 玉米大斑病 | 12 |
| 番茄黄化曲叶病毒病 | 番茄二斑叶螨危害 | 8 |

玉米灰斑病仅有 52 张测试图片，其中 12 张被判为玉米大斑病。该类召回率约 77%，明显低于总体准确率。若要改进模型，可先检查验证集中这两类的错例，再用独立数据验证改进效果。

**适用范围**　数据按图片随机划分。即使去除了完全相同的文件，同一植株的不同照片或近似图片仍可能跨集合出现。实际田间的光照、背景和拍摄角度也可能影响表现。模型仅供教学和实验，预测分数不能作为病害诊断依据。

## 重新训练与评估

### 1. 准备数据

从 [PlantVillage 数据集](https://github.com/spMohanty/PlantVillage-Dataset) 下载彩色图片。将 `raw/color/` 下的 38 个类别目录直接放入 `dataset/raw/`，不要保留外层 `color` 目录，也不要混入灰度图或分割图。

```text
dataset/raw/
├── Apple___Apple_scab/
│   └── example.jpg
├── Apple___healthy/
└── ...
```

### 2. 依次运行脚本

重新训练和测试会覆盖同名模型及评估文件。若要保留当前版本，请先备份 `checkpoints/best_model.pth` 和 `results/`。

```bash
python split_data.py
python train.py
python test.py
```

1. **划分数据**　[split_data.py](split_data.py) 按文件内容去重，使用随机种子 42，按类别以约 8∶1∶1 的比例复制到训练、验证和测试目录。原图保留。若划分目录已存在，脚本会停止以避免覆盖。
2. **训练模型**　[train.py](train.py) 首次运行时需要联网下载 ImageNet 预训练权重。[model.py](model.py) 将图片缩放到 224 × 224 并按 ImageNet 参数标准化，训练时额外随机水平翻转。训练冻结骨干网络，仅用 Adam 和交叉熵损失优化分类层，按验证准确率保存最佳权重和类别顺序。
3. **评估模型**　[test.py](test.py) 加载最佳权重，在测试集上生成分类报告和混淆矩阵。请使用验证集选择超参数，保留测试集用于最终评估。

默认训练 10 轮，批大小为 32，学习率为 0.001。可在 [config.py](config.py) 中调整。程序依次尝试 CUDA、Apple MPS 和 CPU。

## 项目维护与来源

- [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [提交运行问题](https://github.com/LateYu/ResNet18-Plant-Disease-Classification/issues/new?template=bug.md)
- 数据来自 [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset)，模型使用 [TorchVision](https://github.com/pytorch/vision) 的 ResNet18 实现。
