"""使用合成图像检查随附权重，无需下载数据集。"""
from math import isfinite

import torch
from PIL import Image

from config import DEVICE, NUM_CLASSES
from model import image_transform
from predict import load_model, predict


@torch.inference_mode()
def main():
    model, classes = load_model()
    if len(classes) != NUM_CLASSES or classes != sorted(set(classes)):
        raise ValueError('类别数量或顺序与 ImageFolder 约定不符')
    image = Image.new('RGB', (320, 240), (58, 130, 68))
    batch = image_transform()(image).unsqueeze(0).to(DEVICE)
    logits = model(batch)
    if logits.shape != (1, NUM_CLASSES) or not torch.isfinite(logits).all():
        raise ValueError('模型输出维度错误或包含非有限值')
    top = predict(image, model, classes)
    if len(top) != 5 or not all(isfinite(s) and 0 <= s <= 1 for _, s in top):
        raise ValueError('Top 5 预测异常')
    print(f'自检通过：设备 {DEVICE}，{len(classes)} 类，权重加载与 Top 5 推理正常。')


if __name__ == '__main__':
    main()
