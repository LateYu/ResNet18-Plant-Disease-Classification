from pathlib import Path
import torch

# 所有路径以项目目录为基准，不受 PyCharm 工作目录影响
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
RAW = DATA / 'raw'
CHECKPOINT = ROOT / 'checkpoints' / 'best_model.pth'
RESULTS = ROOT / 'results'
IMAGE = ROOT / 'images' / 'test.jpg'
SEED = 42
NUM_CLASSES = 38
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001
# 优先使用显卡，其次 Apple 芯片，最后 CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
