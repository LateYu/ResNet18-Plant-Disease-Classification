import torch.nn as nn
from torchvision import models, transforms


def build_model(num_classes, pretrained=False):
    # 训练时加载 ImageNet 权重；预测时直接加载自己的权重，无需联网
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    # 冻结特征提取层，只训练新建的分类层
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def image_transform(training=False):
    # 使用 ImageNet 的均值和标准差，与预训练模型保持一致
    operations = [transforms.Resize((224, 224))]
    if training:
        operations.append(transforms.RandomHorizontalFlip())
    operations.extend([transforms.ToTensor(), transforms.Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return transforms.Compose(operations)
