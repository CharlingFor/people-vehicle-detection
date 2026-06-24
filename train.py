# -*- coding: utf-8 -*-
"""
人车检测 - 模型训练 (最终优化版)
YOLOv8s + 50 epochs + 全面调参
"""
import os, json
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.chdir(r'D:\数据挖掘，人车预测')

from ultralytics import YOLO
from pathlib import Path

print("=" * 60)
print("  人车检测 YOLOv8s 最终训练")
print("  设备: GPU | Epochs: 50 | Batch: 8 | Size: 640")
print("  优化: FocalLoss降权 + 标签平滑 + Dropout + 长预热")
print("=" * 60)

# 验证数据
data_yaml = Path(r'yolo_dataset\data.yaml')
if not data_yaml.exists():
    print("[ERROR] 数据集未准备")
    exit(1)

# 加载模型
model = YOLO('yolov8s.pt')
n_params = sum(p.numel() for p in model.model.parameters()) / 1e6
print(f"\n模型: YOLOv8s ({n_params:.1f}M 参数)")

# ==================== 训练 ====================
results = model.train(
    data=str(data_yaml),
    epochs=50,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    # --- 学习率策略 ---
    lr0=0.01,          # 初始学习率
    lrf=0.005,         # 最终学习率系数 (更低=更精细收敛)
    warmup_epochs=5.0, # 更长预热(大模型需要更稳定的起步)
    warmup_momentum=0.8,
    cos_lr=True,       # 余弦退火
    # --- 优化器与正则化 ---
    optimizer='AdamW',
    weight_decay=0.001,# 增大权重衰减(防过拟合)
    momentum=0.937,
    # --- 损失函数 ---
    box=7.5,           # 边界框损失权重
    cls=0.3,           # 分类损失降权(缓解类别不平衡)
    dfl=1.5,
    label_smoothing=0.1, # 标签平滑(改善尾部类泛化)
    # --- 数据增强 ---
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    fliplr=0.5,
    flipud=0.0,
    mosaic=1.0,
    mixup=0.15,        # 增大MixUp(更好缓解不平衡)
    copy_paste=0.1,    # 新增: Copy-Paste增强(复制粘贴稀有目标)
    close_mosaic=10,   # 最后10轮关闭Mosaic
    erasing=0.4,       # 随机擦除增强
    # --- 早停与保存 ---
    patience=15,       # 50轮中给更多耐心
    # --- 模型结构 ---
    pretrained=True,
    amp=False,         # 关闭混合精度(已知精度损失)
    dropout=0.1,       # 分类头Dropout(正则化)
    # --- 路径 ---
    project='models',
    name='people_vehicle_detect',
    exist_ok=True,
    # --- 其他 ---
    seed=42,           # 固定随机种子(可复现)
    deterministic=True,
    nbs=64,            # 名义批次大小(正确缩放学习率)
    single_cls=False,
)

# ==================== 验证最佳模型 ====================
best_pt = str(Path(results.save_dir) / 'weights' / 'best.pt')
print(f"\n{'=' * 60}")
print(f"  验证最佳模型: {best_pt}")

best_model = YOLO(best_pt)
metrics = best_model.val(data=str(data_yaml), split='val', device=0, verbose=False)

    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)
    mp = float(metrics.box.mp)
    mr = float(metrics.box.mr)

    print(f"  mAP@0.5:      {map50:.4f}")
    print(f"  mAP@0.5:0.95: {map5095:.4f}")
    print(f"  Precision:    {mp:.4f}")
    print(f"  Recall:       {mr:.4f}")
    print(f"  模型路径: {best_pt}")

    # 导出ONNX
    print("\n导出ONNX模型...")
    best_model.export(format='onnx', imgsz=640, half=False)

    # 保存最终指标
    with open('final_metrics.json', 'w', encoding='utf-8') as f:
        json.dump({
            'model': 'YOLOv8s',
            'epochs': 50,
            'mAP50': round(map50, 4),
            'mAP50_95': round(map5095, 4),
            'precision': round(mp, 4),
            'recall': round(mr, 4),
            'params_M': round(n_params, 1),
        }, f, indent=2)

print(f"\n{'=' * 60}")
print(f"  训练完成! 运行: python inference.py")
print(f"{'=' * 60}")
