import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import DATA, DEVICE, BATCH_SIZE, RESULTS
from model import image_transform
from predict import load_model


def main():
    model, classes = load_model()
    dataset = ImageFolder(DATA / 'test', transform=image_transform())
    if dataset.classes != classes:
        raise ValueError('测试集类别与模型不一致')
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    true, pred = [], []
    # 测试阶段只做前向传播，不更新参数
    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(DEVICE))
            true.extend(labels.tolist())
            pred.extend(outputs.argmax(dim=1).cpu().tolist())
    labels = list(range(len(classes)))
    report = classification_report(true, pred, labels=labels, target_names=classes, zero_division=0)
    RESULTS.mkdir(exist_ok=True)
    summary = f'Accuracy: {accuracy_score(true, pred):.4f}\n\n{report}'
    print(summary)
    (RESULTS / 'classification_report.txt').write_text(summary, encoding='utf-8')
    matrix = confusion_matrix(true, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(20, 18))
    im = ax.imshow(matrix, cmap='Blues')
    ax.set_xticks(labels, classes, rotation=90, fontsize=7)
    ax.set_yticks(labels, classes, fontsize=7)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(RESULTS / 'confusion_matrix.png', dpi=150); plt.close(fig)

if __name__ == '__main__':
    main()
