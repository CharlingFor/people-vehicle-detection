# -*- coding: utf-8 -*-
"""数据可视化分析脚本 - 使用matplotlib生成报告用图表"""
import json
import os
import numpy as np
from collections import Counter
import matplotlib
matplotlib.use('Agg')  # 非交互模式，直接保存图片
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ==================== 中文字体设置 ====================
# 尝试多种中文字体
for font_name in ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei']:
    try:
        plt.rcParams['font.sans-serif'] = [font_name]
        plt.rcParams['axes.unicode_minus'] = False
        break
    except:
        continue

out_dir = r"D:\数据挖掘，人车预测\figures"
os.makedirs(out_dir, exist_ok=True)

# ==================== 加载数据 ====================
data_path = r"D:\数据挖掘，人车预测\train_dataset\train.json"
with open(data_path, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]
IMG_W, IMG_H = 1280, 720

# ==================== 图1: 类别分布柱状图 ====================
label_counter = Counter(ann["label"] for ann in annotations)
labels_sorted = label_counter.most_common()

fig, ax = plt.subplots(figsize=(16, 8))
names = [x[0] for x in labels_sorted]
counts = [x[1] for x in labels_sorted]
colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
bars = ax.bar(range(len(names)), counts, color=colors)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('标注数量', fontsize=12)
ax.set_xlabel('类别', fontsize=12)
ax.set_title(f'训练集22个类别标注数量分布 (总计 {sum(counts)} 个标注)', fontsize=14, fontweight='bold')

# 添加数值标签
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
            str(count), ha='center', va='bottom', fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "01_class_distribution.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图1: 类别分布柱状图")

# ==================== 图2: 人车大类分布饼图 ====================
person_cats = {"Pedestrian", "PersonSitting", "BiCyclist", "MotorCyclist", "TricycleOpenHuman"}
vehicle_cats = set(label_counter.keys()) - person_cats

person_count = sum(label_counter[c] for c in person_cats)
vehicle_count = sum(label_counter[c] for c in vehicle_cats)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 人大类 vs 车大类
ax = axes[0]
ax.pie([person_count, vehicle_count], labels=[f'行人相关\n({person_count})', f'车辆相关\n({vehicle_count})'],
       autopct='%1.1f%%', colors=['#FF6B6B', '#4ECDC4'], startangle=90, explode=(0.02, 0.02))
ax.set_title('人-车大类分布', fontsize=13, fontweight='bold')

# 人类细分
ax = axes[1]
person_data = {c: label_counter[c] for c in person_cats}
person_items = sorted(person_data.items(), key=lambda x: x[1], reverse=True)
ax.pie([x[1] for x in person_items], labels=[f'{x[0]}\n({x[1]})' for x in person_items],
       autopct='%1.1f%%', startangle=90)
ax.set_title('行人类别细分', fontsize=13, fontweight='bold')

# Top N 车辆类别
ax = axes[2]
top_vehicles = sorted([(c, label_counter[c]) for c in vehicle_cats], key=lambda x: x[1], reverse=True)[:7]
other_vehicles = sum(label_counter[c] for c in vehicle_cats) - sum(x[1] for x in top_vehicles)
top_vehicles.append(("其他车辆", other_vehicles))
ax.pie([x[1] for x in top_vehicles], labels=[f'{x[0]}\n({x[1]})' for x in top_vehicles],
       autopct='%1.1f%%', startangle=90)
ax.set_title('车辆类别细分 (Top7+其他)', fontsize=13, fontweight='bold')

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "02_person_vehicle_pie.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图2: 人车大类分布饼图")

# ==================== 图3: 标注框宽高分布散点图 ====================
box_widths, box_heights, box_labels = [], [], []
for ann in annotations:
    box = ann["box"]
    if box["xmin"] is None or box["xmax"] is None:
        continue
    w = box["xmax"] - box["xmin"]
    h = box["ymax"] - box["ymin"]
    if w > 0 and h > 0:
        box_widths.append(w)
        box_heights.append(h)
        box_labels.append(ann["label"])

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 散点图
ax = axes[0]
unique_labels = list(set(box_labels))
cmap = plt.cm.tab20
for i, lbl in enumerate(unique_labels):
    xs = [box_widths[j] for j, l in enumerate(box_labels) if l == lbl]
    ys = [box_heights[j] for j, l in enumerate(box_labels) if l == lbl]
    ax.scatter(xs, ys, s=1, alpha=0.5, color=cmap(i % 20 / 20), label=f'{lbl}' if len(xs) > 100 else None)
ax.set_xlabel('框宽度 (像素)', fontsize=12)
ax.set_ylabel('框高度 (像素)', fontsize=12)
ax.set_title(f'标注框尺寸散点分布 (宽高均值: {np.mean(box_widths):.1f}×{np.mean(box_heights):.1f})', fontsize=13, fontweight='bold')
ax.set_xlim(0, IMG_W)
ax.set_ylim(0, IMG_H)

# 热力图
ax2 = axes[1]
h = ax2.hist2d(box_widths, box_heights, bins=50, cmap='hot')
ax2.set_xlabel('框宽度 (像素)', fontsize=12)
ax2.set_ylabel('框高度 (像素)', fontsize=12)
ax2.set_title('标注框尺寸热力分布', fontsize=13, fontweight='bold')
plt.colorbar(h[3], ax=ax2, label='频次')

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "03_box_size_distribution.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图3: 标注框尺寸分布图")

# ==================== 图4: 每张图片标注数量分布 ====================
img_ann_count = Counter(ann["filename"] for ann in annotations)
counts_per_img = list(img_ann_count.values())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
ax.hist(counts_per_img, bins=40, edgecolor='black', alpha=0.7, color='steelblue')
ax.axvline(np.mean(counts_per_img), color='red', linestyle='--', linewidth=2, label=f'均值: {np.mean(counts_per_img):.1f}')
ax.axvline(np.median(counts_per_img), color='green', linestyle='--', linewidth=2, label=f'中位数: {np.median(counts_per_img):.1f}')
ax.set_xlabel('每张图片标注数量', fontsize=12)
ax.set_ylabel('图片数量', fontsize=12)
ax.set_title('每张图片标注数量分布直方图', fontsize=13, fontweight='bold')
ax.legend()

ax2 = axes[1]
ax2.boxplot(counts_per_img, vert=True, patch_artist=True, boxprops=dict(facecolor='lightblue'))
ax2.set_ylabel('每张图片标注数量', fontsize=12)
ax2.set_title('每张图片标注数量箱线图', fontsize=13, fontweight='bold')
ax2.text(1.15, np.mean(counts_per_img), f'均值={np.mean(counts_per_img):.1f}\n中位数={np.median(counts_per_img):.1f}\n最小={np.min(counts_per_img)}\n最大={np.max(counts_per_img)}',
         fontsize=10, verticalalignment='center')

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "04_annotations_per_image.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图4: 每张图片标注数量分布")

# ==================== 图5: 遮挡和截断统计 ====================
occluded = sum(1 for ann in annotations if ann.get("occluded", 0) == 1)
truncated = sum(1 for ann in annotations if ann.get("truncated", 0) == 1)
normal = len(annotations) - occluded - truncated + sum(1 for ann in annotations if ann.get("occluded", 0) == 1 and ann.get("truncated", 0) == 1)

fig, ax = plt.subplots(figsize=(8, 8))
sizes = [len(annotations) - occluded, occluded, truncated]
labels = [f'正常目标\n{len(annotations)-occluded}', f'被遮挡目标\n{occluded}', f'被截断目标\n{truncated}']
ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=['#2ECC71', '#E74C3C', '#F39C12'],
       startangle=90, explode=(0, 0.03, 0.03))
ax.set_title('标注目标遮挡/截断情况统计', fontsize=14, fontweight='bold')
fig.savefig(os.path.join(out_dir, "05_occlusion_truncation.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图5: 遮挡截断统计")

# ==================== 图6: 样本图片可视化 ====================
from PIL import Image
from PIL import ImageDraw, ImageFont

img_dir = r"D:\数据挖掘，人车预测\train_dataset\train_images"

# 按标注数排序，取前4张密集图片
img_ann_list = sorted(img_ann_count.items(), key=lambda x: x[1], reverse=True)
sample_imgs = [img_ann_list[0], img_ann_list[len(img_ann_list)//5], img_ann_list[len(img_ann_list)//2], img_ann_list[-1]]

label_colors = {}
for i, label in enumerate(label_counter.keys()):
    hue = i / len(label_counter)
    r = int((np.sin(hue * 2 * np.pi * 0.8) * 0.5 + 0.5) * 255)
    g = int((np.sin(hue * 2 * np.pi * 0.8 + 2.09) * 0.5 + 0.5) * 255)
    b = int((np.sin(hue * 2 * np.pi * 0.8 + 4.18) * 0.5 + 0.5) * 255)
    label_colors[label] = (r, g, b)

fig, axes = plt.subplots(2, 2, figsize=(16, 9))
axes = axes.flatten()

for idx, (fname, count) in enumerate(sample_imgs):
    img_path = os.path.join(img_dir, os.path.basename(fname))
    if os.path.exists(img_path):
        img = Image.open(img_path)
        # 降低分辨率以加快处理
        img = img.resize((640, 360), Image.LANCZOS)
        draw = ImageDraw.Draw(img)
        
        # 绘制标注框
        scale_x, scale_y = 640/1280, 360/720
        img_anns = [a for a in annotations if a["filename"] == fname]
        for ann in img_anns[:50]:  # 最多显示50个框
            box = ann["box"]
            if box["xmin"] is None:
                continue
            color = label_colors.get(ann["label"], (255, 255, 255))
            draw.rectangle([
                box["xmin"] * scale_x, box["ymin"] * scale_y,
                box["xmax"] * scale_x, box["ymax"] * scale_y
            ], outline=color, width=2)
        
        axes[idx].imshow(img)
        axes[idx].set_title(f'{os.path.basename(fname)}  ({count}个标注)', fontsize=11)
        axes[idx].axis('off')

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "06_sample_images_with_boxes.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图6: 样本图片标注可视化")

# ==================== 图7: 类别与框尺寸关系气泡图 ====================
fig, ax = plt.subplots(figsize=(14, 8))

for label in label_counter:
    ws, hs = [], []
    for ann in annotations:
        if ann["label"] == label:
            box = ann["box"]
            if box["xmin"] is None:
                continue
            w = box["xmax"] - box["xmin"]
            h = box["ymax"] - box["ymin"]
            if w > 0 and h > 0:
                ws.append(w)
                hs.append(h)
    if ws:
        mw, mh = np.mean(ws), np.mean(hs)
        size = np.sqrt(label_counter[label]) * 2
        ax.scatter(mw, mh, s=size, alpha=0.6, label=f'{label} ({label_counter[label]})')
        ax.annotate(label, (mw, mh), fontsize=7, ha='center', va='bottom', xytext=(0, 5), textcoords='offset points')

ax.set_xlabel('平均框宽度 (像素)', fontsize=12)
ax.set_ylabel('平均框高度 (像素)', fontsize=12)
ax.set_title('各类别平均框尺寸气泡图 (气泡大小=标注数量)', fontsize=14, fontweight='bold')
ax.axline((0, 0), slope=IMG_H/IMG_W, color='gray', linestyle='--', alpha=0.5, label='图像宽高比参考')
ax.legend(loc='upper left', fontsize=6, ncol=2)
plt.tight_layout()
fig.savefig(os.path.join(out_dir, "07_class_box_bubble.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图7: 类别框尺寸气泡图")

# ==================== 图8: 类别不平衡可视化 ====================
fig, ax = plt.subplots(figsize=(14, 8))

sorted_labels = label_counter.most_common()
names_list = [x[0] for x in sorted_labels]
counts_list = [x[1] for x in sorted_labels]

# 对数变换
log_counts = np.log10(counts_list)
colors = plt.cm.RdYlGn(np.array(counts_list) / max(counts_list))

bars = ax.barh(range(len(names_list)), counts_list, color=colors)
ax.set_yticks(range(len(names_list)))
ax.set_yticklabels(names_list, fontsize=10)
ax.set_xlabel('标注数量', fontsize=12)
ax.set_title('类别不平衡分析 (Car类别占主导, 长尾分布明显)', fontsize=14, fontweight='bold')

# 标注占比
total = sum(counts_list)
for i, (name, count) in enumerate(zip(names_list, counts_list)):
    pct = count / total * 100
    ax.text(count + 50, i, f'{count} ({pct:.1f}%)', va='center', fontsize=9)

ax.axvline(x=total/22, color='red', linestyle='--', linewidth=1.5, label=f'均匀分布参考线 ({total//22})')
ax.legend(fontsize=10)

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "08_class_imbalance.png"), dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图8: 类别不平衡分析图")

# ==================== 综合统计摘要输出 ====================
print("\n" + "="*60)
print("                   数据统计摘要")
print("="*60)
print(f"  总标注数量:        {len(annotations):>8}")
print(f"  有标注图片数:      {len(img_ann_count):>8}")
print(f"  平均每图标注数:    {np.mean(counts_per_img):>8.2f}")
print(f"  类别数量:          {len(label_counter):>8}")
print(f"  图像分辨率:        {IMG_W}×{IMG_H}")
print(f"  最大类别:          {sorted_labels[0][0]} ({sorted_labels[0][1]}个)")
print(f"  最小类别:          {sorted_labels[-1][0]} ({sorted_labels[-1][1]}个)")
print(f"  类别不平衡比:      {sorted_labels[0][1]/sorted_labels[-1][1]:>8.1f}:1")
print(f"  遮挡比例:          {occluded/len(annotations)*100:>7.2f}%")
print(f"  截断比例:          {truncated/len(annotations)*100:>7.2f}%")
print(f"  框宽度范围:        {min(box_widths):.0f} ~ {max(box_widths):.0f} px")
print(f"  框高度范围:        {min(box_heights):.0f} ~ {max(box_heights):.0f} px")
print("="*60)
print(f"\n所有图表已保存到: {out_dir}\n")
