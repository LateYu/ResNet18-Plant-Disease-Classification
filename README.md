# 基于 ResNet18 的植物叶片病害识别系统

用 PyTorch 和 ResNet18 识别 PlantVillage 数据集中的 38 种作物与叶片状态组合，涵盖健康叶片和多种病害。上传一张叶片照片，即可在 Streamlit 页面查看模型预测的前 5 个类别及其分数。

仓库提供[训练好的模型](checkpoints/best_model.pth)和[评估结果](results/)。**运行识别界面无需下载数据集或重新训练。**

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
python -m streamlit run app.py
```

打开终端显示的本地地址。在「叶片识别」页上传 JPG、JPEG 或 PNG 图片，在「模型评估」页查看训练曲线、混淆矩阵和分类报告。

如需在命令行预测，请在项目根目录创建 `images` 文件夹，将照片保存为 `images/test.jpg`，然后运行 `python predict.py`。也可以在 [config.py](config.py) 中修改 `IMAGE` 路径。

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
