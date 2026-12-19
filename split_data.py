"""将原始数据按类别划分为训练、验证和测试集。"""
import random
import shutil
import hashlib
from config import DATA, RAW, SEED, NUM_CLASSES


def main():
    random.seed(SEED)
    classes = sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith('.'))
    if len(classes) != NUM_CLASSES:
        raise ValueError('请将 PlantVillage 彩色版本的38个类别文件夹放入 dataset/raw')
    # 不覆盖已有数据，避免误删用户文件
    if any((DATA / name).exists() for name in ('train', 'val', 'test')):
        raise FileExistsError('划分目录已存在。如需重新划分，请先备份并手动删除 train、val、test')
    seen = set()
    plans = []
    for folder in classes:
        files = []
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in ('.jpg', '.jpeg', '.png') or not path.is_file():
                continue
            # 去除完全相同的文件，减少重复图片跨集合泄漏
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                files.append(path)
        random.shuffle(files)
        n = len(files)
        if n < 10:
            raise ValueError(f'{folder.name} 图片不足10张')
        a, b = int(n * 0.8), int(n * 0.9)
        plans.append((folder.name, files[:a], files[a:b], files[b:]))
    for name, train, val, test in plans:
        for split, files in [('train', train), ('val', val), ('test', test)]:
            target = DATA / split / name
            target.mkdir(parents=True)
            for path in files:
                shutil.copy2(path, target / path.name)
        print(f'{name}: 训练 {len(train)} / 验证 {len(val)} / 测试 {len(test)}')

if __name__ == '__main__':
    main()
