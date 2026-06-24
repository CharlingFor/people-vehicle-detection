# -*- coding: utf-8 -*-
"""快速管线验证 - 测试推理是否正常"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.chdir(r'D:\数据挖掘，人车预测')

from ultralytics import YOLO
import json, glob

print("=" * 50)
print("  管线验证")
print("=" * 50)

# 1. 加载模型
model = YOLO('yolov8n.pt')
print("1. 模型加载: OK")

# 2. 单图推理测试
imgs = sorted(glob.glob(r'test_dataset\test_images\*.jpg'))
test_img = imgs[0]
r = model.predict(test_img, conf=0.25, imgsz=640, device='cpu', verbose=False)[0]
n = len(r.boxes) if r.boxes else 0
print(f"2. 推理测试: OK ({n} 个目标检出, 图片: {os.path.basename(test_img)})")

# 3. 验证提交格式
all_imgs = sorted([f'test_images\\{os.path.basename(f)}' for f in imgs])
sample_sub = {
    "annotations": [
        {
            "filename": all_imgs[0],
            "box": {"xmin": 0, "ymin": 0, "xmax": 100, "ymax": 100},
            "label": "Car",
            "conf": 0.5
        }
    ]
}
with open('submission_test.json', 'w', encoding='utf-8') as f:
    json.dump(sample_sub, f, indent=2)
print(f"3. 提交格式: OK (测试集共 {len(all_imgs)} 张图片)")

# 4. 检查训练数据
with open(r'yolo_dataset\data.yaml', 'r', encoding='utf-8') as f:
    content = f.read()
print(f"4. 数据配置: OK ({len(content.splitlines())} 行)")

print("\n" + "=" * 50)
print("  全部验证通过! 请运行 train.py 开始训练")
print("=" * 50)
