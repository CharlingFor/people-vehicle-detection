# -*- coding: utf-8 -*-
"""
数据预处理脚本：将原始JSON标注转换为YOLO格式
22个类别映射 + 训练/验证集划分
"""
import json
import os
import shutil
from collections import Counter
from pathlib import Path

# ==================== 配置 ====================
BASE_DIR = Path(r"D:\数据挖掘，人车预测")
TRAIN_JSON = BASE_DIR / "train_dataset" / "train.json"
TRAIN_IMG_DIR = BASE_DIR / "train_dataset" / "train_images"
TEST_IMG_DIR = BASE_DIR / "test_dataset" / "test_images"

# 输出目录（YOLO格式）
YOLO_DIR = BASE_DIR / "yolo_dataset"
os.makedirs(YOLO_DIR / "images" / "train", exist_ok=True)
os.makedirs(YOLO_DIR / "images" / "val", exist_ok=True)
os.makedirs(YOLO_DIR / "labels" / "train", exist_ok=True)
os.makedirs(YOLO_DIR / "labels" / "val", exist_ok=True)

# ==================== 22个类别映射 ====================
CLASS_NAMES = [
    "Pedestrian",        # 0  普通行人
    "PersonSitting",     # 1  坐着的人
    "BiCyclist",         # 2  骑车的人(自行车)
    "MotorCyclist",      # 3  骑车的人(摩托车)
    "TricycleOpenHuman", # 4  三轮车(人骑)
    "Car",               # 5  两厢/三厢车
    "van",               # 6  厢式货车
    "Truck",             # 7  小货车
    "LightTruck",        # 8  轻卡
    "HeavyTruck",        # 9  牵引车/水泥车等重卡
    "EngineTruck",       # 10 工程车辆
    "Pickup",            # 11 皮卡车
    "LargeBus",          # 12 大型单层客车
    "MediumBus",         # 13 中小型客车
    "CampusBus",         # 14 校车
    "Motorcycle",        # 15 摩托车
    "Bike",              # 16 自行车
    "TricycleClosed",    # 17 三轮车(封闭)
    "TricycleOpenMotor", # 18 三轮车(敞篷机动)
    "Machineshop",       # 19 其它特殊车辆
    "MMcar",             # 20 小型电动车
    "OtherCar",          # 21 小型客车
]

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# ==================== 加载数据 ====================
print("加载训练集标注...")
with open(TRAIN_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

annotations = data["annotations"]

# 按图片分组
img_annotations = {}
for ann in annotations:
    fname = ann["filename"]
    if fname not in img_annotations:
        img_annotations[fname] = []
    img_annotations[fname].append(ann)

print(f"总图片数: {len(img_annotations)}, 总标注数: {len(annotations)}")

# ==================== 划分训练/验证集 (90/10) ====================
import random
random.seed(42)
all_images = list(img_annotations.keys())
random.shuffle(all_images)

split_idx = int(len(all_images) * 0.9)
train_images = all_images[:split_idx]
val_images = all_images[split_idx:]

print(f"训练集: {len(train_images)} 张, 验证集: {len(val_images)} 张")

# ==================== 转换标注格式 ====================
IMG_W, IMG_H = 1280, 720

def convert_and_copy(img_list, split_name):
    """将标注转为YOLO格式: class_idx x_center y_center w h (归一化)"""
    total_boxes = 0
    skipped = 0

    for fname in img_list:
        basename = os.path.basename(fname)
        img_src = TRAIN_IMG_DIR / basename
        img_dst = YOLO_DIR / "images" / split_name / basename

        # 复制图片
        if img_src.exists():
            shutil.copy2(img_src, img_dst)

        # 写YOLO标签文件
        label_name = os.path.splitext(basename)[0] + ".txt"
        label_path = YOLO_DIR / "labels" / split_name / label_name

        with open(label_path, "w") as f:
            for ann in img_annotations[fname]:
                box = ann["box"]
                label = ann["label"]

                # 跳过无效标注
                if box["xmin"] is None or box["ymin"] is None or \
                   box["xmax"] is None or box["ymax"] is None:
                    skipped += 1
                    continue
                if label not in CLASS_TO_IDX:
                    skipped += 1
                    continue

                xmin, ymin = box["xmin"], box["ymin"]
                xmax, ymax = box["xmax"], box["ymax"]

                if xmax <= xmin or ymax <= ymin:
                    skipped += 1
                    continue

                # YOLO格式: class x_center y_center width height (归一化)
                x_center = ((xmin + xmax) / 2) / IMG_W
                y_center = ((ymin + ymax) / 2) / IMG_H
                width = (xmax - xmin) / IMG_W
                height = (ymax - ymin) / IMG_H

                cls_idx = CLASS_TO_IDX[label]
                f.write(f"{cls_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                total_boxes += 1

    return total_boxes, skipped

train_boxes, train_skip = convert_and_copy(train_images, "train")
val_boxes, val_skip = convert_and_copy(val_images, "val")

print(f"训练集标注框: {train_boxes} (跳过 {train_skip} 个无效)")
print(f"验证集标注框: {val_boxes} (跳过 {val_skip} 个无效)")

# ==================== 生成data.yaml配置文件 ====================
yaml_content = f"""# YOLO数据集配置文件
path: {YOLO_DIR.as_posix()}  # 数据集根目录
train: images/train  # 训练集图片路径(相对path)
val: images/val      # 验证集图片路径(相对path)

# 类别数量
nc: 22

# 类别名称
names:
  0: Pedestrian
  1: PersonSitting
  2: BiCyclist
  3: MotorCyclist
  4: TricycleOpenHuman
  5: Car
  6: van
  7: Truck
  8: LightTruck
  9: HeavyTruck
  10: EngineTruck
  11: Pickup
  12: LargeBus
  13: MediumBus
  14: CampusBus
  15: Motorcycle
  16: Bike
  17: TricycleClosed
  18: TricycleOpenMotor
  19: Machineshop
  20: MMcar
  21: OtherCar
"""

with open(YOLO_DIR / "data.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

print(f"\nYOLO格式数据集已保存到: {YOLO_DIR}")
print(f"配置文件: {YOLO_DIR / 'data.yaml'}")

# ==================== 类别映射保存 ====================
class_map = {"class_names": CLASS_NAMES, "class_to_idx": CLASS_TO_IDX, "idx_to_class": {v: k for k, v in CLASS_TO_IDX.items()}}
with open(BASE_DIR / "class_map.json", "w", encoding="utf-8") as f:
    json.dump(class_map, f, ensure_ascii=False, indent=2)

print(f"类别映射已保存到: {BASE_DIR / 'class_map.json'}")
print("\n=== 数据预处理完成! ===")
