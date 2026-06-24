# -*- coding: utf-8 -*-
"""
一键运行完整流程
1. 数据预处理
2. 可视化分析
3. 模型训练
4. 推理与提交
"""
import subprocess
import sys
import os
from pathlib import Path

BASE_DIR = Path(r"D:\数据挖掘，人车预测")

def run_step(description, script_name):
    """运行单步脚本"""
    print(f"\n{'#'*60}")
    print(f"# {description}")
    print(f"{'#'*60}")
    
    script = BASE_DIR / script_name
    if not script.exists():
        print(f"[ERROR] 脚本不存在: {script}")
        return False
    
    result = subprocess.run([sys.executable, str(script)], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] {description} 失败!")
        return False
    print(f"[OK] {description} 完成!")
    return True


def main():
    print("="*60)
    print("  人车检测 - 完整分析流程")
    print("="*60)

    steps = [
        ("Step 1: 数据统计分析", "analyze_data.py"),
        ("Step 2: 数据可视化", "visualize_data.py"),
        ("Step 3: 数据预处理 (JSON→YOLO格式)", "preprocess_data.py"),
        ("Step 4: 模型训练", "train_model.py"),
        ("Step 5: 推理与提交", "inference.py"),
    ]

    for desc, script in steps:
        if not run_step(desc, script):
            print(f"\n⚠️  流程在 '{desc}' 中断")
            print("   请检查错误信息后重试")
            return

    print(f"\n{'='*60}")
    print(f"  ✅ 全部流程完成!")
    print(f"  提交文件: {BASE_DIR / 'submission.json'}")
    print(f"  可视化图表: {BASE_DIR / 'figures'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
