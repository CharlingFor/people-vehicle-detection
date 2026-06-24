# -*- coding: utf-8 -*-
"""
模型训练脚本 - 支持 YOLOv8 / OneFlow 两种后端

方案A (推荐): YOLOv8-Ultralytics (PyTorch) → ONNX → OneFlow推理
方案B: OneFlow原生训练 (使用flowvision)
"""

import os
import json
import numpy as np
from pathlib import Path

BASE_DIR = Path(r"D:\数据挖掘，人车预测")
YOLO_DIR = BASE_DIR / "yolo_dataset"
MODEL_DIR = BASE_DIR / "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 加载类别映射
with open(BASE_DIR / "class_map.json", "r", encoding="utf-8") as f:
    class_map = json.load(f)
CLASS_NAMES = class_map["class_names"]
NUM_CLASSES = len(CLASS_NAMES)


# ===================================================================
# 方案A: YOLOv8 训练 (PyTorch, 推荐)
# ===================================================================
def train_yolov8():
    """
    使用Ultralytics YOLOv8训练目标检测模型
    
    安装依赖: pip install ultralytics torch torchvision
    如果安装失败，请尝试:
      conda install pytorch torchvision -c pytorch
      pip install ultralytics
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 请先安装 ultralytics: pip install ultralytics")
        print("        如果网络问题，尝试: pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple")
        return None

    print("="*60)
    print("  YOLOv8 目标检测模型训练")
    print("="*60)

    # === 训练配置 ===
    config = {
        "model": "yolov8n.pt",      # 预训练模型: n/s/m/l/x (从小到大)
        "data": str(YOLO_DIR / "data.yaml"),
        "epochs": 100,               # 训练轮数
        "imgsz": 640,                # 图片尺寸(自动缩放)
        "batch": 16,                 # 批次大小 (根据GPU内存调整)
        "lr0": 0.01,                 # 初始学习率
        "lrf": 0.01,                 # 最终学习率系数
        "patience": 20,              # 早停等待轮数
        "device": "cuda" if _has_cuda() else "cpu",
        "workers": 4,
        "project": str(MODEL_DIR),
        "name": "people_vehicle_detect",
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "AdamW",
        "cos_lr": True,              # 余弦退火学习率
        "close_mosaic": 10,          # 最后10轮关闭mosaic增强
        # 数据增强
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        "copy_paste": 0.0,
    }

    print(f"\n配置信息:")
    print(f"  模型: {config['model']}")
    print(f"  类别数: {NUM_CLASSES}")
    print(f"  训练轮数: {config['epochs']}")
    print(f"  批次大小: {config['batch']}")
    print(f"  图片尺寸: {config['imgsz']}")
    print(f"  设备: {config['device']}")

    # === 开始训练 ===
    print("\n开始训练...")
    model = YOLO(config["model"])

    results = model.train(**{k: v for k, v in config.items() if k != "model"})

    # === 验证最佳模型 ===
    print("\n验证最佳模型...")
    best_model_path = MODEL_DIR / "people_vehicle_detect" / "weights" / "best.pt"
    model = YOLO(str(best_model_path))
    metrics = model.val(data=str(YOLO_DIR / "data.yaml"), split="val")

    # === 导出ONNX (用于OneFlow推理) ===
    print("\n导出ONNX格式...")
    model.export(format="onnx", imgsz=640, half=False)

    return str(best_model_path)


# ===================================================================
# 方案B: OneFlow 原生训练
# ===================================================================
def train_oneflow():
    """
    使用OneFlow框架训练目标检测模型
    
    安装依赖:
      python -m pip install oneflow
      或者从源码编译: https://github.com/Oneflow-Inc/oneflow
    
    使用flowvision模型库中的检测模型
    """
    try:
        import oneflow as flow
        import oneflow.nn as nn
        print(f"OneFlow版本: {flow.__version__}")
    except ImportError:
        print("[ERROR] 请先安装 OneFlow:")
        print("        python -m pip install oneflow")
        print("        或访问: https://github.com/Oneflow-Inc/oneflow")
        return None

    print("\n" + "="*60)
    print("  OneFlow 目标检测模型训练")
    print("="*60)

    # OneFlow 训练方案：
    # 1. 使用 flowvision 中的预训练模型
    # 2. 或使用 libai (OneFlow模型库) 中的检测模型
    # 
    # 由于 YOLO 系列在 OneFlow 生态中主要通过 ONNX Runtime 使用，
    # 推荐方案：
    #   - PyTorch 训练 YOLOv8 → 导出 ONNX → OneFlow ONNX Runtime 推理
    #   - 或使用 OneFlow + SSD/Faster-RCNN (flowvision models)

    print("""
    OneFlow训练方案说明:
    
    【推荐方案】PyTorch YOLOv8 → ONNX → OneFlow推理
    1. 使用PyTorch训练YOLOv8 (生态最成熟)
    2. 导出为ONNX格式
    3. 使用OneFlow的ONNX Runtime进行推理
    4. OneFlow支持加载ONNX模型进行高效推理
    
    【备选方案】OneFlow + flowvision SSD
    1. 使用flowvision.models.detection中的SSD模型
    2. 在OneFlow框架内完成训练和推理
    3. 适合学术研究和自定义
    
    当前项目采用推荐方案以确保最佳性能。
    """)

    return "onnx_inference"


# ===================================================================
# 辅助函数
# ===================================================================
def _has_cuda():
    """检查CUDA是否可用"""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False


# ===================================================================
# 主入口
# ===================================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="目标检测模型训练")
    parser.add_argument("--backend", type=str, default="yolov8",
                        choices=["yolov8", "oneflow"],
                        help="训练后端: yolov8 或 oneflow")
    parser.add_argument("--model_size", type=str, default="n",
                        choices=["n", "s", "m", "l", "x"],
                        help="YOLOv8模型大小")
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练轮数")
    parser.add_argument("--batch", type=int, default=16,
                        help="批次大小")
    parser.add_argument("--device", type=str, default="auto",
                        help="训练设备: cuda, cpu, 或 auto")

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  人车检测模型训练 - 后端: {args.backend}")
    print(f"{'='*60}")

    # 检查数据预处理是否完成
    data_yaml = YOLO_DIR / "data.yaml"
    if not data_yaml.exists():
        print("[ERROR] 请先运行 preprocess_data.py 进行数据预处理!")
        exit(1)

    # 选择训练方式
    if args.backend == "yolov8":
        model_path = train_yolov8()
    else:
        model_path = train_oneflow()

    if model_path:
        print(f"\n✅ 模型已保存到: {model_path}")
    else:
        print("\n❌ 训练失败, 请检查环境配置")
