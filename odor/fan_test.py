# -*- coding: utf-8 -*-
"""ファンの動作確認：3秒ON → 3秒OFF を3回くり返す（Ctrl+Cで止める）"""
import time
from odor_core import Fan, load_config

cfg = load_config()
fan = Fan(cfg["fan_gpio"])
try:
    for i in range(3):
        print(f"[{i+1}/3] ファンON");  fan.set(True);  time.sleep(3)
        print(f"[{i+1}/3] ファンOFF"); fan.set(False); time.sleep(3)
finally:
    fan.set(False)
    print("終了（ファンOFF）")
