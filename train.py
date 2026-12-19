import random
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib
matplotlib.use('Agg')  # 保存图表，不弹出窗口
import matplotlib.pyplot as plt
from config import *
from model import build_model, image_transform


def run_epoch(model, loader, criterion, optimizer=None):
    # 冻结骨干网络时保持 BN 的统计量不变；分类层仍可计算梯度
    model.eval()
    if optimizer is not None:
        model.fc.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        # 验证时不计算梯度，减少显存占用
        with torch.set_grad_enabled(optimizer is not None):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if optimizer is not None:
                optimizer.zero_grad()  # 清除上一批次梯度
                loss.backward()        # 反向传播
                optimizer.step()       # 更新分类层参数
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    train = ImageFolder(DATA / 'train', transform=image_transform(True))
    val = ImageFolder(DATA / 'val', transform=image_transform())
    if len(train.classes) != NUM_CLASSES or train.class_to_idx != val.class_to_idx:
        raise ValueError('训练集和验证集类别不一致或不是38类')
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = build_model(len(train.classes), pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)
    CHECKPOINT.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    best = -1.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    print('训练设备:', DEVICE)
    for epoch in range(EPOCHS):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, criterion)
        for key, value in zip(history, [tl, vl, ta, va]):
            history[key].append(value)
        print(f'Epoch {epoch+1}/{EPOCHS}: loss={tl:.4f}, acc={ta:.2%}, val_loss={vl:.4f}, val_acc={va:.2%}')
        # 仅根据验证集选择最佳模型，不使用测试集调参
        if va > best:
            best = va
            torch.save({'state_dict': model.state_dict(), 'classes': train.classes, 'epoch': epoch+1}, CHECKPOINT)
        (RESULTS / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    for metric, ylabel, filename in [('loss', 'Loss', 'loss_curve.png'), ('acc', 'Accuracy', 'accuracy_curve.png')]:
        plt.figure(figsize=(8, 5))
        for split in ('train', 'val'):
            plt.plot(range(1, EPOCHS+1), history[f'{split}_{metric}'], label=split)
        plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
        plt.savefig(RESULTS / filename, dpi=150); plt.close()
    print('最佳验证准确率:', best)

if __name__ == '__main__':
    main()
