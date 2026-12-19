import torch
from PIL import Image
from config import CHECKPOINT, DEVICE, IMAGE
from model import build_model, image_transform


def load_model():
    # 权重与类别名称一起保存，避免预测时类别编号错位
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    classes = checkpoint['classes']
    model = build_model(len(classes))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(DEVICE).eval()
    return model, classes


@torch.inference_mode()
def predict(image, model, classes):
    # 增加 batch 维度：(3,224,224) -> (1,3,224,224)
    tensor = image_transform()(image.convert('RGB')).unsqueeze(0).to(DEVICE)
    probabilities = torch.softmax(model(tensor), dim=1)[0]
    scores, indices = probabilities.topk(min(5, len(classes)))
    return [(classes[i], float(s)) for s, i in zip(scores.cpu(), indices.cpu().tolist())]


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='预测单张叶片图片的前五个类别')
    default_image = IMAGE if IMAGE.is_file() else IMAGE.with_name('tomato_early_blight.jpg')
    parser.add_argument('image', nargs='?', default=default_image,
                        help='默认读取 images/test.jpg，文件不存在时使用番茄早疫病样例')
    args = parser.parse_args()
    model, classes = load_model()
    with Image.open(args.image) as image:
        for name, score in predict(image, model, classes):
            print(f'{name}: {score:.2%}')
