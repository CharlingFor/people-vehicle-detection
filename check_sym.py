# -*- coding: utf-8 -*-
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

FILE = r"D:\数据挖掘，人车预测\中期进度报告.md"
with open(FILE, "r", encoding="utf-8") as f:
    text = f.read()

# Check for common emoji/symbol ranges
bad = []
for i, ch in enumerate(text):
    cp = ord(ch)
    if cp >= 0x1F300 and cp <= 0x1F9FF:  # Emoji range
        bad.append(f"U+{cp:04X}")
    elif cp in (0x2192, 0x2190, 0x2191, 0x2193):  # Arrows
        bad.append(f"U+{cp:04X}")
    elif cp in (0x2713, 0x2714):  # Checkmarks
        bad.append(f"U+{cp:04X}")

if bad:
    print("Found:", bad)
else:
    print("OK - no special symbols found")
