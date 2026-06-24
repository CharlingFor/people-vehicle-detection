# -*- coding: utf-8 -*-
"""生成最终模型各类别AP50柱状图（用于PPT第14页）"""
import json, os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ==================== 中文字体 ====================
for font_name in ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']:
    try:
        plt.rcParams['font.sans-serif'] = [font_name]
        plt.rcParams['axes.unicode_minus'] = False
        break
    except:
        continue

# ==================== 数据 ====================
# 来自 final_metrics.json + 验证结果
class_ap = {
    "MediumBus":           0.828,  "Car":           0.788,
    "MotorCyclist":        0.782,  "EngineTruck":   0.728,
    "Pickup":              0.725,  "van":           0.695,
    "LargeBus":            0.690,  "HeavyTruck":    0.671,
    "TricycleClosed":      0.585,  "Pedestrian":    0.573,
    "LightTruck":          0.474,  "TricycleOpenHuman": 0.445,
    "Truck":               0.433,  "CampusBus":     0.404,
    "Bike":                0.380,  "BiCyclist":     0.342,
    "PersonSitting":       0.273,  "Motorcycle":    0.200,
    "TricycleOpenMotor":   0.113,  "Machineshop":   0.060,
    "MMcar":               0.000,  "OtherCar":      0.000,
}

# 按AP50降序排列
sorted_items = sorted(class_ap.items(), key=lambda x: x[1], reverse=True)
names = [x[0] for x in sorted_items]
aps = [x[1] for x in sorted_items]

# 训练样本数
sample_counts = {
    "Car": 9193, "MotorCyclist": 3552, "Pedestrian": 1809, "Truck": 1631,
    "HeavyTruck": 1570, "van": 1427, "LargeBus": 1129, "LightTruck": 389,
    "Pickup": 326, "BiCyclist": 308, "Motorcycle": 295,
    "TricycleOpenMotor": 280, "EngineTruck": 257, "TricycleClosed": 184,
    "Machineshop": 79, "Bike": 54, "TricycleOpenHuman": 36,
    "MediumBus": 24, "OtherCar": 21, "MMcar": 16,
    "PersonSitting": 14, "CampusBus": 2,
}
samples = [sample_counts.get(n, 0) for n in names]

# ==================== 配色 ====================
# 按颜色梯度：高AP→绿，中→黄，低→红
colors = []
for ap in aps:
    if ap >= 0.5:
        colors.append('#2ECC71')  # 绿色
    elif ap >= 0.3:
        colors.append('#F39C12')  # 橙色
    else:
        colors.append('#E74C3C')  # 红色

# ==================== 图表一：各类别AP50柱状图 ====================
fig, ax = plt.subplots(figsize=(18, 8))

bars = ax.bar(range(len(names)), aps, color=colors, edgecolor='white', linewidth=0.5)

# 标注数值
for bar, ap, s in zip(bars, aps, samples):
    y_pos = bar.get_height() + 0.015
    ax.text(bar.get_x() + bar.get_width()/2., y_pos,
            f'{ap:.3f}\n({s})', ha='center', va='bottom', fontsize=6.5)

# 平均线
avg_ap = np.mean(aps)
ax.axhline(y=0.509, color='blue', linestyle='--', linewidth=1.5, 
           label=f'mAP@0.5 = {0.509}')

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
ax.set_ylabel('AP@0.5', fontsize=12)
ax.set_xlabel('类别（括号内为训练样本数）', fontsize=12)
ax.set_title('YOLOv8s 最终模型 —— 22类 AP@0.5 指标', fontsize=16, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.legend(fontsize=11, loc='upper right')

# 图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ECC71', label='AP >= 0.5（13类）'),
    Patch(facecolor='#F39C12', label='0.3 <= AP < 0.5（5类）'),
    Patch(facecolor='#E74C3C', label='AP < 0.3（4类）'),
]
ax.legend(handles=legend_elements + [plt.Line2D([0],[0],color='blue',linestyle='--',label=f'mAP=0.509')],
          fontsize=9, loc='upper right')

plt.tight_layout()
fig.savefig(r'D:\数据挖掘，人车预测\figures\09_final_ap50.png', dpi=200, bbox_inches='tight')
plt.close()
print("[OK] 图9: 各类别AP50柱状图")


# ==================== 图表二：训练样本 vs AP50 散点图 ====================
fig, ax = plt.subplots(figsize=(14, 8))

for i, (name, ap, s) in enumerate(zip(names, aps, samples)):
    if s == 0:
        continue
    ax.scatter(np.log10(s), ap, s=np.sqrt(s)/3, alpha=0.7, color=colors[i])
    # 只标注有意义的点
    if ap < 0.2 or ap > 0.7 or s < 50:
        offset_y = 0.025 if i % 2 == 0 else -0.04
        ax.annotate(name, (np.log10(s), ap), fontsize=7, 
                   ha='center', textcoords='offset points', xytext=(0, 8*offset_y))

ax.set_xlabel('训练样本数（log10）', fontsize=12)
ax.set_ylabel('AP@0.5', fontsize=12)
ax.set_title('训练样本数 vs AP@0.5 —— 类别不平衡效应', fontsize=14, fontweight='bold')
ax.set_ylim(-0.05, 1.0)
ax.grid(True, alpha=0.3)

# 趋势线
valid = [(s_, ap_) for s_, ap_ in zip(samples, aps) if s_ > 0 and ap_ > 0]
if len(valid) > 3:
    xs = np.array([np.log10(s) for s, _ in valid])
    ys = np.array([ap for _, ap in valid])
    z = np.polyfit(xs, ys, 1)
    p = np.poly1d(z)
    x_range = np.linspace(min(xs), max(xs), 100)
    ax.plot(x_range, p(x_range), '--', color='gray', alpha=0.5, linewidth=1)

plt.tight_layout()
fig.savefig(r'D:\数据挖掘，人车预测\figures\10_sample_vs_ap.png', dpi=200, bbox_inches='tight')
plt.close()
print("[OK] 图10: 样本数vsAP散点图")


# ==================== 图表三：实验对比柱状图 ====================
fig, ax = plt.subplots(figsize=(12, 7))

experiments = ['YOLOv8n\nCPU\n30eps', 'YOLOv8n\nGPU+AMP\n30eps', 
               'YOLOv8n\nGPU\n30eps', 'YOLOv8s\nGPU\n50eps']
map50 = [0.430, 0.358, 0.424, 0.509]
map5095 = [0.280, 0.226, 0.276, 0.340]
precision = [0.557, 0.542, 0.629, 0.630]
recall = [0.401, 0.314, 0.386, 0.464]

x = np.arange(len(experiments))
width = 0.2

bars1 = ax.bar(x - 1.5*width, map50, width, label='mAP@0.5', color='#2ECC71')
bars2 = ax.bar(x - 0.5*width, map5095, width, label='mAP@0.5:0.95', color='#3498DB')
bars3 = ax.bar(x + 0.5*width, precision, width, label='Precision', color='#F39C12')
bars4 = ax.bar(x + 1.5*width, recall, width, label='Recall', color='#E74C3C')

for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01,
                f'{h:.3f}', ha='center', va='bottom', fontsize=7)

ax.set_xticks(x)
ax.set_xticklabels(experiments, fontsize=9)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('四次对比实验 —— 性能指标汇总', fontsize=15, fontweight='bold')
ax.set_ylim(0, 0.85)
ax.legend(fontsize=10, ncol=4, loc='upper center')
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
fig.savefig(r'D:\数据挖掘，人车预测\figures\11_experiment_comparison.png', dpi=200, bbox_inches='tight')
plt.close()
print("[OK] 图11: 实验对比图")

print("\n全部图表已保存到 figures/ 目录")
