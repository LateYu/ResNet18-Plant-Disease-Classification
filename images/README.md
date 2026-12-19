# 叶片预测样例

这六张照片取自 [PlantVillage 彩色图片集](https://github.com/spMohanty/PlantVillage-Dataset/tree/master/raw/color) 在本项目中的测试划分。仅修改文件名，原始类别和文件名如下。两张番茄叶片分别对应首页的正确与误判案例。

在项目根目录运行 `python predict.py images/corn_rust.jpg`，或在 Streamlit 页面上传任意一张图片。

| 示例 | 真实类别 | 原始文件名 |
| --- | --- | --- |
| [tomato_early_blight.jpg](tomato_early_blight.jpg) | `Tomato___Early_blight` | `011aa278-a39e-40b0-b6e4-2e2f835889f0___RS_Erly.B 8251.JPG` |
| [tomato_misclassified.jpg](tomato_misclassified.jpg) | `Tomato___Early_blight` | `00c5c908-fc25-4710-a109-db143da23112___RS_Erly.B 7778.JPG` |
| [apple_healthy.jpg](apple_healthy.jpg) | `Apple___healthy` | `01efa999-757d-487e-8250-27c7854c0ca8___RS_HL 7515.JPG` |
| [corn_rust.jpg](corn_rust.jpg) | `Corn_(maize)___Common_rust_` | `RS_Rust 1563.JPG` |
| [grape_black_rot.jpg](grape_black_rot.jpg) | `Grape___Black_rot` | `03663632-d350-4f00-92f3-ca6ac2639b22___FAM_B.Rot 5102.JPG` |
| [potato_late_blight.jpg](potato_late_blight.jpg) | `Potato___Late_blight` | `01a8cc9f-074a-4866-87c8-bb5a9e3895b4___RS_LB 2968.JPG` |

数据来源参考论文：Mohanty, Hughes & Salathé (2016). [Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419)。

[上游数据集说明](https://github.com/spMohanty/PlantVillage-Dataset/blob/master/README_HF.md)标注的图片许可为 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。本目录的六张图片沿用该许可。
