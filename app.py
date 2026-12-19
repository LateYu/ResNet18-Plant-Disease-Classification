import streamlit as st
from PIL import Image
from config import CHECKPOINT, RESULTS
from predict import load_model, predict

st.set_page_config(page_title='植物叶片病害识别', page_icon='🌿', layout='wide')
st.title('🌿 基于 ResNet18 的植物叶片病害识别系统')
st.caption('PlantVillage 38 类 · PyTorch 迁移学习')

@st.cache_resource
def cached_model(version):
    # 权重文件更新时间变化时重新加载模型
    return load_model()

recognition, evaluation = st.tabs(['叶片识别', '模型评估'])
with recognition:
    if not CHECKPOINT.exists():
        st.warning('请先运行 train.py 生成模型权重。')
    else:
        uploaded = st.file_uploader('上传叶片图片', type=['jpg', 'jpeg', 'png'])
        if uploaded is not None:
            try:
                image = Image.open(uploaded).convert('RGB')
                left, right = st.columns(2)
                left.image(image, caption='待识别叶片', width=350)
                model, classes = cached_model(CHECKPOINT.stat().st_mtime_ns)
                results = predict(image, model, classes)
                with right:
                    st.subheader(results[0][0].replace('___', ' / '))
                    st.metric('预测置信度', f'{results[0][1]:.2%}')
                    for name, score in results:
                        st.progress(score, text=f'{name}: {score:.2%}')
            except Exception as error:
                st.error(f'识别失败：{error}')
    st.info('模型仅用于教学，概率不等于诊断可靠性，真实农田图片可能识别错误。')
with evaluation:
    for filename in ['loss_curve.png', 'accuracy_curve.png', 'confusion_matrix.png']:
        path = RESULTS / filename
        if path.exists():
            st.image(str(path), caption=filename)
    report = RESULTS / 'classification_report.txt'
    if report.exists():
        st.code(report.read_text(encoding='utf-8'), language=None)
    else:
        st.caption('运行 train.py 和 test.py 后查看评估结果。')
