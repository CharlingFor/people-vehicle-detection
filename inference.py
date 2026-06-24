# -*- coding: utf-8 -*-
"""
推理脚本 - 对测试集进行目标检测并生成 submission.json
运行: python inference.py
"""
import os, json, glob
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.chdir(r'D:\数据挖掘，人车预测')

from ultralytics import YOLO

# ==================== 配置 ====================
# 自动检测最新模型
candidates = [
    r'runs\detect\models\people_vehicle_detect\weights\best.pt',
    r'models\people_vehicle_detect\weights\best.pt',
]
BEST_MODEL = next((p for p in candidates if os.path.exists(p)), candidates[0])
TEST_DIR = r'test_dataset\test_images'
OUTPUT_FILE = r'submission.json'
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMG_SIZE = 640

# 加载类别映射
with open('class_map.json', 'r', encoding='utf-8') as f:
    class_map = json.load(f)
IDX_TO_CLASS = {int(k): v for k, v in class_map['idx_to_class'].items()}

# ==================== 加载模型 ====================
if not os.path.exists(BEST_MODEL):
    print(f"[ERROR] 模型文件不存在: {BEST_MODEL}")
    print("  请先运行:  python train.py")
    exit(1)

print(f"加载模型: {BEST_MODEL}")
model = YOLO(BEST_MODEL)

# ==================== 推理 ====================
test_images = sorted(glob.glob(os.path.join(TEST_DIR, '*.jpg')))
print(f"测试集图片数: {len(test_images)}")
print(f"置信度阈值: {CONF_THRESHOLD}, IoU阈值: {IOU_THRESHOLD}")
print(f"开始推理...")

results = model.predict(
    source=TEST_DIR,
    conf=CONF_THRESHOLD,
    iou=IOU_THRESHOLD,
    imgsz=IMG_SIZE,
    device='cpu',
    save=False,
    verbose=False,
)

# ==================== 解析结果 ====================
annotations = []
total_boxes = 0

for result in results:
    if result.boxes is None or len(result.boxes) == 0:
        continue

    filename = os.path.basename(result.path)
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)

    for box, score, cls_id in zip(boxes, scores, cls_ids):
        if score < CONF_THRESHOLD:
            continue
        label = IDX_TO_CLASS.get(cls_id, f'class_{cls_id}')
        annotations.append({
            "filename": f"test_images\\{filename}",
            "box": {
                "xmin": round(float(box[0]), 1),
                "ymin": round(float(box[1]), 1),
                "xmax": round(float(box[2]), 1),
                "ymax": round(float(box[3]), 1)
            },
            "label": label,
            "conf": round(float(score), 4)
        })
        total_boxes += 1

print(f"检测到 {total_boxes} 个目标 (分布在 {len(set(a['filename'] for a in annotations))} 张图片)")

# ==================== 生成提交文件 ====================
submission = {"annotations": annotations}
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(submission, f, ensure_ascii=False, indent=4)

print(f"\n✅ 提交文件已生成: {OUTPUT_FILE}")
print(f"   标注总数: {len(annotations)}")
print(f"   文件大小: {os.path.getsize(OUTPUT_FILE)/1024:.1f} KB")

# ==================== 统计分析 ====================
from collections import Counter
label_counts = Counter(a['label'] for a in annotations)
print(f"\n各类别检测数量 (Top 10):")
for label, count in label_counts.most_common(10):
    print(f"  {label}: {count}")

undetected = [name for name in class_map['class_names'] if name not in label_counts]
if undetected:
    print(f"\n未检出的类别: {undetected}")
