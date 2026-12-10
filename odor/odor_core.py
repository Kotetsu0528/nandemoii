# -*- coding: utf-8 -*-
"""
においセンサー共通モジュール（Raspberry Pi Zero 2 W + BME688 + ファン）

・センサーは常にヒーター温度を数段階で切り替えながら読み続ける（サンプラー）
・1回の測定（セッション）は「換気→基準値→吹く→閉じ込め→戻し」の段階で進む
・セッションごとに「基準値との比」などの特徴量を計算し、品質を判定して保存する

ハードなしで試すときは環境変数 ODOR_FAKE=1 を付けて実行すると疑似センサーで動く。
"""
import csv
import json
import math
import os
import random
import statistics
import subprocess
import threading
import time
import uuid
from collections import deque
from datetime import datetime

# ------------------------------------------------------------------
# 設定（config.json があれば上書きされる）
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_CONFIG = {
    # ヒーター温度（℃）と加熱時間（ms）。この順で繰り返し読む
    "heater_profiles": [[200, 150], [250, 150], [300, 150], [350, 150]],
    "fan_gpio": 18,
    # 測定の段階: [名前, 秒数, ファンON/OFF]
    "phases": [
        ["purge", 15, True],      # 換気（前の人の息を追い出す）
        ["baseline", 6, False],   # 基準値（部屋の空気）
        ["blow", 4, True],        # 吹く（ファンで吸い込む）
        ["hold", 15, False],      # 閉じ込め（反応を待つ）
        ["recover", 20, True],    # 戻し（次の人のために換気）
    ],
    "baseline_window_s": 4.0,     # 基準値は baseline 段階の最後の何秒を使うか
    "min_delta_rh": 3.0,          # 息が入ったと判断する湿度の上昇（%RH）
    "max_baseline_cv": 0.05,      # 基準値のばらつきの上限（5%）
    "warmup_s": 1200,             # 電源投入後、これより前の測定は warming_up 扱い
    "min_confidence": 0.5,        # これ未満の確信度なら「判定できない」
    "time_scale": 1.0,            # 動作確認用（段階の秒数を何倍にするか）。本番は 1.0
    "data_dir": os.path.join(BASE_DIR, "data"),
    "model_path": os.path.join(BASE_DIR, "models", "odor_model.pkl"),
}

LABELS = ["normal", "alcohol", "tobacco", "garlic", "coffee"]
LABELS_JA = {"normal": "普通の息", "alcohol": "酒（アルコール）", "tobacco": "たばこ",
             "garlic": "にんにく", "coffee": "コーヒー", "blank": "吹かない（空気のみ）"}
ADULT_ONLY_LABELS = {"alcohol", "tobacco"}


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    path = os.path.join(BASE_DIR, "config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    if os.environ.get("ODOR_TIME_SCALE"):
        cfg["time_scale"] = float(os.environ["ODOR_TIME_SCALE"])
    if os.environ.get("ODOR_DATA_DIR"):
        cfg["data_dir"] = os.environ["ODOR_DATA_DIR"]
        cfg["model_path"] = os.path.join(cfg["data_dir"], "odor_model.pkl")
    cfg["baseline_window_s_scaled"] = cfg["baseline_window_s"] * cfg["time_scale"]
    os.makedirs(os.path.join(cfg["data_dir"], "sessions"), exist_ok=True)
    os.makedirs(os.path.dirname(cfg["model_path"]), exist_ok=True)
    return cfg


FAKE = os.environ.get("ODOR_FAKE") == "1"


# ------------------------------------------------------------------
# センサー
# ------------------------------------------------------------------
class Sensor:
    """BME688。ヒーター温度の設定を番号（プロファイル）で切り替えて読む。"""

    def __init__(self, profiles):
        import bme680
        try:
            s = bme680.BME680(bme680.I2C_ADDR_PRIMARY)
        except (RuntimeError, IOError):
            s = bme680.BME680(bme680.I2C_ADDR_SECONDARY)
        s.set_humidity_oversample(bme680.OS_2X)
        s.set_pressure_oversample(bme680.OS_4X)
        s.set_temperature_oversample(bme680.OS_8X)
        s.set_filter(bme680.FILTER_SIZE_3)
        s.set_gas_status(bme680.ENABLE_GAS_MEAS)
        for i, (temp, dur) in enumerate(profiles):
            s.set_gas_heater_temperature(int(temp), nb_profile=i)
            s.set_gas_heater_duration(int(dur), nb_profile=i)
        self.s = s
        self.profiles = profiles

    def read(self, idx):
        self.s.select_gas_heater_profile(idx)
        for _ in range(5):
            if self.s.get_sensor_data():
                d = self.s.data
                return {"T": d.temperature, "RH": d.humidity, "P": d.pressure,
                        "gas": d.gas_resistance if d.heat_stable else None}
            time.sleep(0.05)
        return None


class FakeSensor:
    """ハードなしで動作確認するための疑似センサー。"""

    def __init__(self, profiles):
        self.profiles = profiles
        self.base = [60000, 45000, 30000, 18000][: len(profiles)] + [15000] * max(0, len(profiles) - 4)
        self.breath = 0.0           # 0..1 息の濃さ
        self.kind = "normal"
        self.fan_on = False
        self.blowing = False
        self.t0 = time.time()

    def read(self, idx):
        time.sleep(float(os.environ.get("ODOR_FAKE_DELAY", "0.05")))
        # 吹いている間は息で満たされ、その後はファンONで速く、OFFでゆっくり抜ける
        if self.blowing:
            self.breath = min(1.0, self.breath + 0.3)
        else:
            self.breath *= 0.90 if self.fan_on else 0.995
        sens = {"normal": [0.10, 0.12, 0.15, 0.10], "alcohol": [0.60, 0.70, 0.55, 0.35],
                "tobacco": [0.25, 0.35, 0.45, 0.40], "garlic": [0.45, 0.30, 0.25, 0.50],
                "coffee": [0.20, 0.40, 0.30, 0.20]}.get(self.kind, [0.1] * 4)
        k = sens[idx % len(sens)]
        g = self.base[idx] * (1 - k * self.breath) * (1 + random.gauss(0, 0.004))
        return {"T": 26 + 3 * self.breath, "RH": 45 + 30 * self.breath + random.gauss(0, 0.2),
                "P": 1010.0, "gas": g}



# ------------------------------------------------------------------
# ファン（GPIO18 → IRF520 の SIG）
# ------------------------------------------------------------------
class Fan:
    def __init__(self, pin, fake=False):
        self.pin = pin
        self.fake = fake
        self.dev = None
        self.on = False
        if fake:
            return
        try:
            from gpiozero import OutputDevice
            self.dev = OutputDevice(pin, active_high=True, initial_value=False)
        except Exception:
            self.dev = None
            self._pinctrl(False)

    def _pinctrl(self, on):
        try:
            subprocess.run(["pinctrl", "set", str(self.pin), "op", "dh" if on else "dl"],
                           check=False, capture_output=True)
        except FileNotFoundError:
            pass

    def set(self, on):
        self.on = bool(on)
        if self.fake:
            return
        if self.dev is not None:
            self.dev.on() if on else self.dev.off()
        else:
            self._pinctrl(on)


# ------------------------------------------------------------------
# 特徴量と品質判定
# ------------------------------------------------------------------
def feature_columns(profiles):
    cols = []
    for temp, _ in profiles:
        t = int(temp)
        cols += [f"lr_min_{t}", f"lr_end_{t}", f"t_min_{t}", f"lr_rec_{t}"]
    cols += ["d_rh", "d_t"]
    return cols


def extract_features(readings, cfg, phase_start):
    """readings: dict のリスト（t, phase, idx, temp, gas, T, RH）
    phase_start: 段階名 -> 開始時刻（秒・セッション開始からの相対）"""
    profiles = cfg["heater_profiles"]
    feats, logs = {}, {}
    quality = "ok"
    reasons = []

    b_end = phase_start["blow"]
    b_start = b_end - cfg.get("baseline_window_s_scaled", cfg["baseline_window_s"])
    blow_t = phase_start["blow"]
    hold_end = phase_start["recover"]

    base_env = [r for r in readings if b_start <= r["t"] < b_end]
    resp_env = [r for r in readings if blow_t <= r["t"] < hold_end]
    if not base_env or not resp_env:
        return None, "sensor_error", ["基準値または反応のデータがありません"], {}

    base_rh = statistics.median(r["RH"] for r in base_env)
    base_t = statistics.median(r["T"] for r in base_env)
    feats["d_rh"] = max(r["RH"] for r in resp_env) - base_rh
    feats["d_t"] = max(r["T"] for r in resp_env) - base_t
    logs.update({"base_rh": round(base_rh, 2), "base_t": round(base_t, 2)})

    max_cv = 0.0
    for idx, (temp, _) in enumerate(profiles):
        t = int(temp)
        base = [r["gas"] for r in base_env if r["idx"] == idx and r["gas"]]
        resp = [(r["t"], r["gas"]) for r in resp_env if r["idx"] == idx and r["gas"]]
        rec = [r["gas"] for r in readings if r["phase"] == "recover" and r["idx"] == idx and r["gas"]]
        if len(base) < 2 or len(resp) < 3:
            return None, "sensor_error", [f"{t}℃のデータが足りません"], logs
        g0 = statistics.median(base)
        cv = statistics.pstdev(base) / g0 if g0 > 0 else 1.0
        max_cv = max(max_cv, cv)
        tmin, gmin = min(resp, key=lambda x: x[1])
        gend = resp[-1][1]
        grec = rec[-1] if rec else gend
        feats[f"lr_min_{t}"] = math.log(gmin / g0)
        feats[f"lr_end_{t}"] = math.log(gend / g0)
        feats[f"t_min_{t}"] = (tmin - blow_t) / cfg.get("time_scale", 1.0)
        feats[f"lr_rec_{t}"] = math.log(grec / g0)
        logs[f"base_gas_{t}"] = round(g0, 1)
        logs[f"base_cv_{t}"] = round(cv, 4)

    if feats["d_rh"] < cfg["min_delta_rh"]:
        quality = "no_breath"
        reasons.append(f"湿度の上昇が {feats['d_rh']:.1f}%RH（基準 {cfg['min_delta_rh']}%RH 未満）")
    elif max_cv > cfg["max_baseline_cv"]:
        quality = "unstable_baseline"
        reasons.append(f"基準値のばらつきが {max_cv*100:.1f}%（基準 {cfg['max_baseline_cv']*100:.0f}% 超）")
    return feats, quality, reasons, logs


# ------------------------------------------------------------------
# 保存
# ------------------------------------------------------------------
META_COLS = ["session_id", "timestamp", "participant", "label", "is_adult",
             "q_garlic_2h", "q_coffee_30m", "q_meal_1h", "q_brush_30m", "q_mouthwash_30m",
             "sample_name", "note", "quality", "quality_reason", "warming_up",
             "pred_label", "pred_conf"]


def features_path(cfg):
    return os.path.join(cfg["data_dir"], "features.csv")


def save_session(cfg, sid, readings, meta, feats, logs):
    raw = os.path.join(cfg["data_dir"], "sessions", f"{sid}.csv")
    with open(raw, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "phase", "idx", "heater_c", "gas_ohm", "temp_c", "rh", "fan"])
        for r in readings:
            w.writerow([round(r["t"], 3), r["phase"], r["idx"], r["temp"],
                        round(r["gas"], 1) if r["gas"] else "", round(r["T"], 2),
                        round(r["RH"], 2), int(r["fan"])])

    fcols = feature_columns(cfg["heater_profiles"])
    lcols = ["base_rh", "base_t"] + [f"{k}_{int(t)}" for t, _ in cfg["heater_profiles"] for k in ("base_gas", "base_cv")]
    header = META_COLS + fcols + lcols
    path = features_path(cfg)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = f.readline().strip().split(",")
        if existing != header:   # ヒーター設定などを変えたときは別ファイルに分ける
            path = path.replace(".csv", f"_{datetime.now():%Y%m%d%H%M}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        row = [meta.get(c, "") for c in META_COLS]
        row += [round(feats[c], 5) if feats and c in feats else "" for c in fcols]
        row += [logs.get(c, "") for c in lcols]
        w.writerow(row)
    return raw, path


# ------------------------------------------------------------------
# 測定ステーション（サンプラー＋セッション進行）
# ------------------------------------------------------------------
class Station:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        profiles = self.cfg["heater_profiles"]
        self.sensor = FakeSensor(profiles) if FAKE else Sensor(profiles)
        self.fan = Fan(self.cfg["fan_gpio"], fake=FAKE)
        self.started = time.time()
        self.lock = threading.Lock()
        self.live = deque(maxlen=1200)          # 画面表示用の最近の値
        self.session = None                     # 実行中のセッション情報
        self.last_result = None
        self.phase = "idle"
        self.phase_end = 0.0
        self.model = None
        self._stop = False
        self.load_model()

    # --- モデル ---
    def load_model(self):
        p = self.cfg["model_path"]
        if os.path.exists(p):
            import joblib
            self.model = joblib.load(p)
        return self.model is not None

    def predict(self, feats):
        if not self.model or not feats:
            return None, None
        cols = self.model["features"]
        if any(c not in feats for c in cols):
            return None, None
        import pandas as pd
        X = pd.DataFrame([[feats[c] for c in cols]], columns=cols)
        proba = self.model["model"].predict_proba(X)[0]
        classes = list(self.model["model"].classes_)
        i = max(range(len(proba)), key=lambda k: proba[k])
        return classes[i], float(proba[i])

    # --- サンプラー ---
    def start(self):
        threading.Thread(target=self._sampler, daemon=True).start()
        return self

    def warming_up(self):
        return (time.time() - self.started) < self.cfg["warmup_s"]

    def _sampler(self):
        profiles = self.cfg["heater_profiles"]
        idx = 0
        while not self._stop:
            try:
                r = self.sensor.read(idx)
            except Exception as e:  # センサー読み取り失敗は少し待って再試行
                print("[sensor] read error:", e)
                time.sleep(0.5)
                continue
            now = time.time()
            if r:
                with self.lock:
                    rec = {"ts": now, "idx": idx, "temp": int(profiles[idx][0]), "gas": r["gas"],
                           "T": r["T"], "RH": r["RH"], "phase": self.phase, "fan": self.fan.on}
                    self.live.append(rec)
                    if self.session is not None:
                        s = dict(rec)
                        s["t"] = now - self.session["t0"]
                        self.session["readings"].append(s)
            idx = (idx + 1) % len(profiles)

    # --- セッション ---
    def busy(self):
        return self.session is not None

    def start_session(self, meta=None, on_phase=None, wait=False):
        with self.lock:
            if self.session is not None:
                raise RuntimeError("busy")
            sid = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
            self.session = {"id": sid, "t0": time.time(), "readings": [], "meta": dict(meta or {})}
        th = threading.Thread(target=self._run_session, args=(on_phase,), daemon=True)
        th.start()
        if wait:
            th.join()
        return sid

    def _run_session(self, on_phase):
        s = self.session
        phase_start = {}
        try:
            for name, dur, fan_on in self.cfg["phases"]:
                phase_start[name] = time.time() - s["t0"]
                with self.lock:
                    self.phase = name
                    self.phase_end = time.time() + dur * self.cfg["time_scale"]
                self.fan.set(fan_on)
                if FAKE:
                    lab = s["meta"].get("label") or s["meta"].get("fake_kind") or "normal"
                    self.sensor.fan_on = fan_on
                    self.sensor.kind = lab if lab in LABELS else "normal"
                    self.sensor.blowing = (name == "blow" and lab != "blank")
                if on_phase:
                    on_phase(name, dur)
                time.sleep(dur * self.cfg["time_scale"])
            self.fan.set(False)
            if FAKE:
                self.sensor.fan_on = False
                self.sensor.blowing = False
            with self.lock:
                readings = list(s["readings"])
                self.phase = "analyzing"
            feats, quality, reasons, logs = extract_features(readings, self.cfg, phase_start)
            pred, conf = self.predict(feats) if quality == "ok" else (None, None)
            meta = s["meta"]
            meta.update({"session_id": s["id"], "timestamp": datetime.now().isoformat(timespec="seconds"),
                         "quality": quality, "quality_reason": " / ".join(reasons),
                         "warming_up": int(self.warming_up()),
                         "pred_label": pred or "", "pred_conf": round(conf, 3) if conf is not None else ""})
            save_session(self.cfg, s["id"], readings, meta, feats, logs)
            self.last_result = {"session_id": s["id"], "quality": quality, "reasons": reasons,
                                "label": pred, "confidence": conf, "features": feats,
                                "finished": time.time(), "meta": meta}
        except Exception as e:
            self.last_result = {"session_id": s["id"], "quality": "sensor_error", "reasons": [str(e)],
                                "label": None, "confidence": None, "features": None,
                                "finished": time.time(), "meta": s["meta"]}
            print("[session] error:", e)
        finally:
            self.fan.set(False)
            with self.lock:
                self.session = None
                self.phase = "idle"
                self.phase_end = 0.0

    def status(self):
        with self.lock:
            left = max(0.0, self.phase_end - time.time()) if self.session else 0.0
            return {"busy": self.session is not None, "phase": self.phase,
                    "seconds_left": round(left, 1), "warming_up": self.warming_up(),
                    "session_id": self.session["id"] if self.session else None}

    def stop(self):
        self._stop = True
        self.fan.set(False)
