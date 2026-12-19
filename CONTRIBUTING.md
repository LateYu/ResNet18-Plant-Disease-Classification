# 参与项目

请从 main 新建分支。提交前按[快速开始](README.md#快速开始)安装依赖，并运行以下检查。

```bash
python check_project.py
python -m unittest discover -s tests -v
git diff --cached --stat
```

自检依赖仓库权重，单元测试使用临时数据。提交界面改动前，请再用 Streamlit 验证图片上传和评估页面。

请勿提交原始数据集、个人照片、环境变量文件或本地路径。涉及训练的修改请记录划分方法、随机种子、训练参数与验证结果。若更换基准权重，请同步核对类别顺序、权重校验值、评估报告和首页示例。

遇到问题时，可使用[运行问题模板](https://github.com/LateYu/ResNet18-Plant-Disease-Classification/issues/new?template=bug.md)反馈。
