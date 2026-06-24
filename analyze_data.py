# -*- coding: utf-8 -*-
"""数据统计与可视化分析脚本"""
import json
import os
from collections import Counter, defaultdict

# ==================== 1. 加载数据 ====================
data_path = r"D:\数据挖掘，人车预测\train_dataset\train.json"
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]
print(f"总标注数量: {len(annotations)}")

# ==================== 2. 标注文件统计 ====================
img_ann_count = Counter()
for ann in annotations:
    img_ann_count[ann["filename"]] += 1

unique_images = len(img_ann_count)
print(f"有标注的图片数量: {unique_images}")
print(f"平均每张图片标注数: {len(annotations) / unique_images:.2f}")

# ==================== 3. 类别分布统计 ====================
label_counter = Counter()
for ann in annotations:
    label_counter[ann["label"]] += 1

print(f"\n类别数量: {len(label_counter)}")
print("各类别标注数量分布:")
for label, count in label_counter.most_common():
    print(f"  {label}: {count}")

# ==================== 4. 遮挡和被截断统计 ====================
occluded_count = sum(1 for ann in annotations if ann.get("occluded", 0) == 1)
truncated_count = sum(1 for ann in annotations if ann.get("truncated", 0) == 1)
print(f"\n被遮挡目标数量: {occluded_count} ({occluded_count/len(annotations)*100:.2f}%)")
print(f"被截断目标数量: {truncated_count} ({truncated_count/len(annotations)*100:.2f}%)")

# ==================== 5. 标注框尺寸统计 ====================
# 检查空标注
empty_boxes = 0
box_widths = []
box_heights = []
box_areas = []
for ann in annotations:
    box = ann["box"]
    if box["xmin"] is None or box["ymin"] is None or box["xmax"] is None or box["ymax"] is None:
        empty_boxes += 1
        continue
    w = box["xmax"] - box["xmin"]
    h = box["ymax"] - box["ymin"]
    if w <= 0 or h <= 0:
        empty_boxes += 1
        continue
    box_widths.append(w)
    box_heights.append(h)
    box_areas.append(w * h)

print(f"\n空/无效标注数量: {empty_boxes}")

import numpy as np
box_widths = np.array(box_widths)
box_heights = np.array(box_heights)
box_areas = np.array(box_areas)

print(f"\n标注框宽度统计: 均值={box_widths.mean():.1f}, 中位数={np.median(box_widths):.1f}, min={box_widths.min():.1f}, max={box_widths.max():.1f}")
print(f"标注框高度统计: 均值={box_heights.mean():.1f}, 中位数={np.median(box_heights):.1f}, min={box_heights.min():.1f}, max={box_heights.max():.1f}")
print(f"标注框面积统计: 均值={box_areas.mean():.1f}, 中位数={np.median(box_areas):.1f}, min={box_areas.min():.1f}, max={box_areas.max():.1f}")

# ==================== 6. 按类别统计框尺寸 ====================
print("\n各类别框尺寸均值:")
for label in label_counter:
    ws = []
    hs = []
    for ann in annotations:
        if ann["label"] == label:
            box = ann["box"]
            if box["xmin"] is None or box["xmax"] is None:
                continue
            w = box["xmax"] - box["xmin"]
            h = box["ymax"] - box["ymin"]
            if w > 0 and h > 0:
                ws.append(w)
                hs.append(h)
    if ws:
        print(f"  {label}: 宽={np.mean(ws):.1f}, 高={np.mean(hs):.1f}, 数量={len(ws)}")
    else:
        print(f"  {label}: 无有效框, 标注数={label_counter[label]}")

# ==================== 7. 训练集图片检查 ====================
img_dir = r"D:\数据挖掘，人车预测\train_dataset\train_images"
all_imgs = set(os.listdir(img_dir))
ann_imgs = set()
for ann in annotations:
    ann_imgs.add(os.path.basename(ann["filename"]))

unlabeled = all_imgs - ann_imgs
print(f"\n训练集图片总数: {len(all_imgs)}")
print(f"有标注图片数: {len(ann_imgs)}")
print(f"无标注图片数: {len(unlabeled)}")

# 保存统计结果
stats = {
    "total_annotations": len(annotations),
    "unique_images": unique_images,
    "avg_per_image": len(annotations) / unique_images,
    "num_classes": len(label_counter),
    "class_distribution": dict(label_counter.most_common()),
    "occluded_ratio": occluded_count / len(annotations),
    "truncated_ratio": truncated_count / len(annotations),
    "box_width_stats": {"mean": float(box_widths.mean()), "median": float(np.median(box_widths)), "min": float(box_widths.min()), "max": float(box_widths.max())},
    "box_height_stats": {"mean": float(box_heights.mean()), "median": float(np.median(box_heights)), "min": float(box_heights.min()), "max": float(box_heights.max())},
}
with open(r"D:\数据挖掘，人车预测\stats.json", "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)

print("\n统计结果已保存至 stats.json")
