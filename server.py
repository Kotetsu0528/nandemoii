"""
from flask import Flask, jsonify
from flask_cors import CORS  # ✨これを入れる！
import time
import bme680
import numpy as np
import threading  # 【追加】バックグラウンドで動かすためのライブラリ
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)  # ✨これを入れる！（全てのアクセスを許可）

# BME688 センサーの初期化
try:
    try:
        sensor = bme680.BME680(bme680.I2C_ADDR_PRIMARY)
    except (RuntimeError, IOError):
        sensor = bme680.BME680(bme680.I2C_ADDR_SECONDARY)

    sensor.set_humidity_oversample(bme680.OS_2X)
    sensor.set_pressure_oversample(bme680.OS_4X)
    sensor.set_temperature_oversample(bme680.OS_8X)
    sensor.set_filter(bme680.FILTER_SIZE_3)
    
    sensor.set_gas_status(bme680.ENABLE_GAS_MEAS)
    sensor.set_gas_heater_temperature(320)
    sensor.set_gas_heater_duration(150)
    sensor.select_gas_heater_profile(0)
    
    print("【aurabine AI】BME688 センサーの初期化に成功しました！")
except Exception as e:
    print(f"センサーの初期化に失敗しました: {e}")
    sensor = None

history_data = []
MAX_HISTORY = 100

# --- 【追加】最新のAI判定結果を一時保存しておく「キャッシュ変数」 ---
latest_ai_result = {
    "success": False,
    "data": {
        "rawOhms": 0.0,
        "score": 0,
        "status": "準備中",
        "message": "AIサーバー起動中...",
        "timestamp": 0
    }
}

def evaluate_odor_ai(temp, hum, press, ohms):
    global history_data
    history_data.append([temp, hum, press, ohms])
    if len(history_data) > MAX_HISTORY:
        history_data.pop(0)
        
    if len(history_data) < 20:
        return 0, "学習中", f"AIが部屋の空気環境を学習しています... ({len(history_data)}/20)", 0.0
        
    X = np.array(history_data)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    current_label = labels[-1]
    
    cluster_ohms_means = []
    for i in range(3):
        cluster_samples = X[labels == i]
        mean_ohms = cluster_samples[:, 3].mean() if len(cluster_samples) > 0 else 0
        cluster_ohms_means.append((i, mean_ohms))
        
    cluster_ohms_means.sort(key=lambda x: x[1], reverse=True)
    
    clean_cluster = cluster_ohms_means[0][0]
    caution_cluster = cluster_ohms_means[1][0]
    warning_cluster = cluster_ohms_means[2][0]
    
    max_clean_ohms = cluster_ohms_means[0][1]
    min_warning_ohms = cluster_ohms_means[2][1]
    
    if current_label == clean_cluster:
        level = "クリーン"
        message = "AI判定：快適で安定した空気状態です。"
    elif current_label == caution_cluster:
        level = "注意"
        message = "AI判定：空気の質に変化（微量なにおい等）を検知しました。"
    else:
        level = "警告"
        message = "AI判定：急激な空気質の悪化（強いにおい等）を検知！"
        
    if max_clean_ohms - min_warning_ohms > 0:
        score = int(((ohms - min_warning_ohms) / (max_clean_ohms - min_warning_ohms)) * 60 + 30)
        if level == "クリーン" and score < 80: score = 85
        score = max(0, min(100, score))
    else:
        score = 100 if level == "クリーン" else (50 if level == "注意" else 20)
        
    return score, level, message, max_clean_ohms

# --- 【追加】2秒おきに「勝手に」計測を繰り返すバックグラウンド関数 ---
def sensor_loop():
    global latest_ai_result
    print("バックグラウンド自動計測を開始しました（2秒間隔）")
    
    while True:
        if sensor and sensor.get_sensor_data() and sensor.data.heat_stable:
            temp = float(sensor.data.temperature)
            hum = float(sensor.data.humidity)
            press = float(sensor.data.pressure)
            raw_ohms = float(sensor.data.gas_resistance)
            
            # AI多変量判定を実行
            score, level, message, ai_baseline = evaluate_odor_ai(temp, hum, press, raw_ohms)
            
            # ラズパイの画面にログを自動出力
            print(f"[AI自動計測] 実測: {raw_ohms:.1f}Ω | T:{temp:.1f}°C H:{hum:.1f}% -> 判定: {level}")
            
            # スマホにいつでも返せるように、最新データを記憶しておく
            latest_ai_result = {
                "success": True if level != "学習中" else False,
                "data": {
                    "rawOhms": raw_ohms,
                    "score": score,
                    "status": level,
                    "message": message,
                    "timestamp": int(time.time())
                }
            }
        else:
            print("センサーが準備中、または読み取りエラーです。")
            
        time.sleep(2)  # 2秒待って次の計測へ

# --- 【変更】スマホからリクエストが来たら、裏で作っておいた最新結果を「即答」するだけ ---
@app.route('/measure', methods=['GET'])
def get_latest_measurement():
    return jsonify(latest_ai_result), 200

if __name__ == '__main__':
    # サーバーを起動する前に、バックグラウンドで自動計測スレッドをスタートさせる
    measurement_thread = threading.Thread(target=sensor_loop, daemon=True)
    measurement_thread.start()
    
    print("AIサーバーを起動します。ポート8080で待機中...")
    app.run(host='0.0.0.0', port=8080)
"""
import copy
import csv
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
import threading
from datetime import datetime
from statistics import median
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import bme680
import pandas as pd
import joblib

app = Flask(__name__)
CORS(app)  # 全てのアクセスを許可

# =========================================================
# 0. 【追加】端末ID（どのセンサーで測ったかを見分ける）
# =========================================================
# 名前は server.py と同じフォルダの device.json に書く。例: {"device_name": "AURA-01"}
DEVICE_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "device.json")


def load_device_name():
    """device.json の device_name を返す。ファイルがなければホスト名を使う"""
    try:
        with open(DEVICE_CONFIG_PATH, encoding="utf-8") as f:
            return str(json.load(f)["device_name"])
    except (OSError, ValueError, KeyError) as e:
        print(f"[端末ID] {DEVICE_CONFIG_PATH} が読めないので、ホスト名を名前に使います: {e}")
        return socket.gethostname()


def read_pi_serial():
    """ラズパイ本体のシリアル番号（CPUごとに違う）。読めなければ 'unknown'"""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Serial"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


DEVICE_NAME = load_device_name()
DEVICE_SERIAL = read_pi_serial()
DEVICE_ID = f"{DEVICE_NAME}-{DEVICE_SERIAL[-8:]}"  # 例: AURA-01-203d77e9（シリアルは下8桁）
print(f"[端末ID] {DEVICE_ID}（シリアル {DEVICE_SERIAL}）")


def with_device_id(result):
    """{"success", "data"} の data に device_id を足したコピーを返す"""
    return {"success": result["success"], "data": dict(result["data"], device_id=DEVICE_ID)}

# --- 【完全維持】元のコードと同じ構造のキャッシュ変数 ---
latest_ai_result = {
    "success": False,
    "data": {
        "rawOhms": 0.0,
        "score": 0,
        "status": "準備中",
        "message": "AIサーバー起動中...",
        "timestamp": 0
    }
}

# --- 【追加】/plot 用：センサーから取得した全ての値のキャッシュ ---
# （アプリが使う /measure の形は変えずに、別の /sensor から返す）
latest_sensor_values = {
    "success": False,
    "data": {
        "timestamp": 0
    }
}

# =========================================================
# 1. 学習済みAIモデルの読み込み
# =========================================================
try:
    model = joblib.load("smell_model.pkl")
    print("[AI準備] AIモデルを読み込みました！")
except FileNotFoundError:
    print("エラー: smell_model.pkl が見つかりません。先に学習を行ってください。")
    exit()

# =========================================================
# 2. BME688センサーの初期化
# =========================================================
# 【追加】ヒーター温度の設定。BME688 に登録できるのは最大10段階（データシート 3.2・5.3.4）
HEATER_TEMPS = [200, 220, 240, 260, 280, 300, 320, 340, 360, 380]  # 0〜9番のヒーター温度（℃）
HEATER_DURATION = 150                    # 各温度の加熱時間（ms）
AI_PROFILE = HEATER_TEMPS.index(320)     # AIの学習に使った320℃の番号（判定にはこの値だけを使う）

try:
    sensor = bme680.BME680(bme680.I2C_ADDR_PRIMARY)
except (RuntimeError, IOError):
    sensor = bme680.BME680(bme680.I2C_ADDR_SECONDARY)

sensor.set_humidity_oversample(bme680.OS_2X)
sensor.set_pressure_oversample(bme680.OS_4X)
sensor.set_temperature_oversample(bme680.OS_8X)
sensor.set_filter(bme680.FILTER_SIZE_3)
sensor.set_gas_status(bme680.ENABLE_GAS_MEAS)
# 【変更】ヒーター温度を0〜9番に登録する
for i, heater_temp in enumerate(HEATER_TEMPS):
    sensor.set_gas_heater_temperature(heater_temp, nb_profile=i)
    sensor.set_gas_heater_duration(HEATER_DURATION, nb_profile=i)
sensor.select_gas_heater_profile(AI_PROFILE)
print("[センサー準備] BME688の初期化に成功しました！")

# =========================================================
# 2-2. 【追加】ポンプ（GPIO18 → MOSFETモジュールの SIG）
# =========================================================
PUMP_GPIO = 18
PUMP_PWM_HZ = 1000        # 【追加】PWM の周波数（Hz）。gpiozero（lgpio）のソフトウェア PWM で無理なく出せる値
PUMP_SOFT_START_S = 1.0   # 【追加】ON にしたとき、0% から設定の強さまで上げる時間（秒）。急に回して電池の電圧が下がるのを防ぐ
PUMP_DEFAULT_POWER = 100  # 【追加】device.json に pump_power が無いときの強さ（%）


# 【追加】ポンプの強さ（%）は device.json の pump_power に保存する（再起動しても同じ強さで回す）
def load_pump_power():
    """device.json の pump_power を返す。無い・読めないときは PUMP_DEFAULT_POWER"""
    try:
        with open(DEVICE_CONFIG_PATH, encoding="utf-8") as f:
            power = int(json.load(f).get("pump_power", PUMP_DEFAULT_POWER))
    except (OSError, ValueError, TypeError, AttributeError):
        return PUMP_DEFAULT_POWER
    return power if 1 <= power <= 100 else PUMP_DEFAULT_POWER


def save_pump_power(percent):
    """device.json の pump_power を書きかえる。device_name などほかの項目はそのまま残す"""
    save_device_setting("pump_power", percent)


def save_device_setting(key, value):
    """【追加】device.json の key を書きかえる（value が None なら消す）。ほかの項目はそのまま残す"""
    try:
        with open(DEVICE_CONFIG_PATH, encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        config = {}
    if value is None:
        config.pop(key, None)
    else:
        config[key] = value
    tmp = DEVICE_CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)
    os.replace(tmp, DEVICE_CONFIG_PATH)  # 書いている途中で電源が切れても、前の device.json が残るように


class Pump:
    """ポンプの ON/OFF と強さ（PWM・%）。gpiozero が使えなければ pinctrl コマンドで ON/OFF だけ動かす"""

    def __init__(self, pin, power):
        self.pin = pin
        self.on = False
        self.power = power  # 強さ（1〜100%）
        self.dev = None
        self.lock = threading.Lock()
        self.ramp_id = 0    # 【追加】ゆっくり上げている途中で OFF や強さの変更が来たら、その上げ方をやめる
        try:
            from gpiozero import PWMOutputDevice
            self.dev = PWMOutputDevice(pin, active_high=True, initial_value=0, frequency=PUMP_PWM_HZ)
        except Exception as e:
            print(f"[ポンプ] gpiozero が使えないので pinctrl を使います（強さは変えられず、ON は 100%）: {e}")
        self.set(False)  # 起動したときは必ず止めておく

    def _write(self, value):
        """0〜1 の強さを GPIO に出す"""
        if self.dev is not None:
            self.dev.value = value
            return
        try:
            subprocess.run(["pinctrl", "set", str(self.pin), "op", "dh" if value > 0 else "dl"],
                           check=False, capture_output=True)
        except FileNotFoundError:
            pass  # ラズパイ以外で動かしたとき

    def _ramp(self, ramp_id):
        """【追加】0% から設定の強さまで、PUMP_SOFT_START_S 秒かけて上げる"""
        steps = 20
        for i in range(1, steps + 1):
            time.sleep(PUMP_SOFT_START_S / steps)
            with self.lock:
                if ramp_id != self.ramp_id:
                    return
                self._write(self.power / 100 * i / steps)

    def set(self, on):
        with self.lock:
            was_on, self.on = self.on, bool(on)
            self.ramp_id += 1
            if not self.on:
                self._write(0)
                return
            if was_on or self.dev is None or PUMP_SOFT_START_S <= 0:
                self._write(self.power / 100)
                return
            ramp_id = self.ramp_id
        threading.Thread(target=self._ramp, args=(ramp_id,), daemon=True).start()

    def set_power(self, percent):
        """【追加】強さ（%）を変える。回っているときはすぐにその強さになる"""
        with self.lock:
            self.power = percent
            self.ramp_id += 1
            if self.on:
                self._write(percent / 100)


pump = Pump(PUMP_GPIO, load_pump_power())

# =========================================================
# 2-3. 【追加】実験の記録（条件名つきでCSVに保存）
# =========================================================
EXPERIMENT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments")


class ExperimentRecorder:
    """記録中は、計測のたびにCSVへ1行書く。目印（くわえた・離した など）は押したときに1行書く"""

    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        self.file = None
        self.writer = None
        self.name = None
        self.label = ""
        self.started = 0.0
        self.rows = 0

    def start(self, label):
        with self.lock:
            if self.file:
                raise RuntimeError("記録中です。先に記録を終了してください。")
            os.makedirs(self.folder, exist_ok=True)
            safe = re.sub(r"[^\w\-]+", "_", label).strip("_")[:40] or "nolabel"
            self.name = f"{datetime.now():%Y%m%d-%H%M%S}_{safe}.csv"
            # Excel で開いても文字化けしないよう BOM 付きの UTF-8 にする
            self.file = open(os.path.join(self.folder, self.name), "w", newline="", encoding="utf-8-sig")
            self.writer = csv.writer(self.file)
            self.writer.writerow(["time", "elapsed_s", "label", "event", "pump",
                                  "temperature", "humidity", "absolute_humidity", "pressure", "heat_stable"]
                                 + [f"gas_{t}" for t in HEATER_TEMPS]
                                 + ["scan_seconds", "ai_status", "device_id", "pump_power", "battery_percent",
                                    "cpu_temp", "battery_voltage", "battery_plugged"])
            self.label, self.started, self.rows = label, time.time(), 0
            return self.name

    def stop(self):
        with self.lock:
            if not self.file:
                return None
            self.file.close()
            self.file = self.writer = None
            return self.name

    def write(self, data, event=""):
        """data は latest_sensor_values["data"] の形。記録中でなければ何もしない
        （目印の行の値は、その時点で最新の計測の値）"""
        with self.lock:
            if not self.file:
                return False
            scan = {s["temp"]: s["gas"] for s in data.get("heater_scan", [])}
            row = [datetime.now().isoformat(timespec="seconds"), round(time.time() - self.started, 1),
                   self.label, event, int(pump.on),
                   data.get("temperature"), data.get("humidity"), data.get("absolute_humidity"),
                   data.get("pressure"), data.get("heat_stable")]
            row += [scan.get(t) for t in HEATER_TEMPS]
            row += [data.get("scan_seconds"), latest_ai_result["data"]["status"], DEVICE_ID, pump.power,
                    latest_battery["percent"], read_cpu_temp(), latest_battery["voltage"],
                    None if latest_battery["plugged"] is None else int(latest_battery["plugged"])]
            self.writer.writerow(["" if v is None else v for v in row])
            self.file.flush()
            self.rows += 1
            return True

    def status(self):
        with self.lock:
            rec = self.file is not None
            return {"recording": rec, "file": self.name if rec else None, "label": self.label if rec else "",
                    "elapsed_s": round(time.time() - self.started) if rec else 0, "rows": self.rows if rec else 0}


recorder = ExperimentRecorder(EXPERIMENT_DIR)

# =========================================================
# 2-4. 【追加】電池残量（PiSugar 3。I2C の 0x57）
# =========================================================
# 番地は PiSugar 3 の I2C データシートどおり：0x02 の bit7 が外部電源あり、
# 0x22（上位）・0x23（下位）が電池の電圧（mV）、0x2A が電池残量（%）
PISUGAR_ADDR = 0x57
BATTERY_INTERVAL_S = 30  # 何秒ごとに電池を読むか

latest_battery = {"available": False, "percent": None, "voltage": None, "plugged": None,
                  "timestamp": 0, "message": "まだ読んでいません"}


def read_pisugar():
    """PiSugar 3 から電池の値を読む。付いていない・ピンが当たっていないときは OSError"""
    from smbus2 import SMBus  # ラズパイ以外で動かしたときも server.py は起動できるように、ここで読む
    with SMBus(1) as bus:
        ctrl = bus.read_byte_data(PISUGAR_ADDR, 0x02)
        mv = bus.read_byte_data(PISUGAR_ADDR, 0x22) << 8 | bus.read_byte_data(PISUGAR_ADDR, 0x23)
        percent = bus.read_byte_data(PISUGAR_ADDR, 0x2A)
    return {"percent": min(percent, 100), "voltage": round(mv / 1000, 3), "plugged": bool(ctrl & 0x80)}


def update_battery():
    """電池を1回読んで latest_battery を書きかえる。読めなかったら、そのわけを message に入れる"""
    global latest_battery
    try:
        values = read_pisugar()
        before = latest_battery["plugged"]
        latest_battery = dict(values, available=True, timestamp=time.time(), message="")
        # 【追加】充電器を抜いた・つないだら、記録中の CSV に目印を残す（電池の持ち時間を測るときの始まりの目印）
        if before is not None and before != values["plugged"]:
            recorder.write(latest_sensor_values["data"],
                           event="充電器をつないだ" if values["plugged"] else "充電器を抜いた")
    except Exception as e:  # OSError（PiSugar が見つからない）、ImportError（smbus2 が無い）など
        message = f"PiSugar 3 が読めません（{e}）"
        if message != latest_battery["message"]:
            print(f"[電池] {message}")
        latest_battery = {"available": False, "percent": None, "voltage": None, "plugged": None,
                          "timestamp": time.time(), "message": message}


def battery_loop():
    while True:
        update_battery()
        update_system()  # 【追加】CPU の温度と、電池が減ったときの安全な停止（下の 2-5）
        time.sleep(BATTERY_INTERVAL_S)

# =========================================================
# 2-5. 【追加】CPU の温度と、電池が減ったら安全に電源を切る
# =========================================================
# 電池が急に切れると SD カードが壊れることがあるので、充電器につながっていない状態で
# 電池の電圧が LOW_BATTERY_V より低い状態が LOW_BATTERY_COUNT 回続いたら、自分で電源を切る。
# % は負荷で大きく揺れるので、電圧で判断する。ポンプが回っている間は電圧が下がって見えるので、低めの値を使う。
# 電源を切るには、Pi で1回だけ次の設定が要る（pai がパスワードなしで電源を切れるようにする）:
#   echo 'pai ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff' > /tmp/aurabine-poweroff
#   sudo visudo -cf /tmp/aurabine-poweroff && sudo install -m 440 /tmp/aurabine-poweroff /etc/sudoers.d/020_aurabine-poweroff
CPU_TEMP_PATH = "/sys/class/thermal/thermal_zone0/temp"
CPU_TEMP_WARN_C = 70          # /plot でこれ以上を赤く出す（80℃ を超えると Pi が自動で遅くなる）
LOW_BATTERY_V = 3.35          # ポンプが止まっているとき、これより低いと「電池が少ない」
LOW_BATTERY_V_PUMP = 3.20     # ポンプが回っているときの値
LOW_BATTERY_COUNT = 3         # 何回続けて低かったら切るか（BATTERY_INTERVAL_S ごとに読むので約1〜1.5分）
SHUTDOWN_CMD = ["sudo", "-n", "/usr/bin/systemctl", "poweroff"]
SHUTDOWN_CHECK_EVERY_S = 600  # 上の設定が済んだかを確かめる間隔（秒）
# 試験用：このファイルがあると、電圧や充電器に関係なく「電池が少ない」と数える（自動で切れる流れを試すとき）。
#   touch /tmp/aurabine-low-battery-test   … 約1〜1.5分で電源が切れる
#   rm /tmp/aurabine-low-battery-test      … 途中でやめるとき
# /tmp は再起動で消えるうえ、電源を切る前にこのファイルを消すので、起動してまたすぐ切れることはない
LOW_BATTERY_TEST_FLAG = "/tmp/aurabine-low-battery-test"

latest_system = {"throttled": None, "can_shutdown": None, "low_battery_count": 0, "low_battery_test": False,
                 "shutdown": "", "timestamp": 0, "soft_shutdown": None, "button_message": ""}
_last_shutdown_check = 0.0
_shutdown_started = False     # 電源を切る命令が通ったら True（二度は送らない）

# vcgencmd get_throttled の値の意味（ビット）
THROTTLED_BITS = [(0x1, "電圧が下がっています"), (0x4, "熱で遅くなっています"), (0x8, "熱で少し遅くしています"),
                  (0x10000, "起動してから電圧が下がったことがあります"),
                  (0x40000, "起動してから熱で遅くなったことがあります")]


def read_cpu_temp():
    """CPU の温度（℃）。読めなければ None"""
    try:
        with open(CPU_TEMP_PATH) as f:
            return round(int(f.read().strip()) / 1000, 1)
    except (OSError, ValueError):
        return None


def read_throttled():
    """vcgencmd get_throttled の値（数）。0 なら、電圧の低下も熱で遅くなったこともない"""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().split("=")[1], 16)
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def describe_throttled(value):
    return [text for bit, text in THROTTLED_BITS if value and value & bit]


def check_can_shutdown():
    """パスワードなしで電源を切れる設定になっているか。sudo -l で一覧を見るだけで、電源は切らない。
    （sudo -l <コマンド> は「パスワードを入れれば使える」ときも成功を返すので、一覧の NOPASSWD: の行を見る）"""
    try:
        r = subprocess.run(["sudo", "-n", "-l"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    if r.returncode != 0:
        return False
    target = " ".join(SHUTDOWN_CMD[2:])
    for line in r.stdout.splitlines():
        if "NOPASSWD:" in line:
            cmds = line.split("NOPASSWD:", 1)[1].split("PASSWD:")[0]  # 後ろに PASSWD: が付いたらそこまで
            if any(c.strip() in (target, "ALL") for c in cmds.split(",")):
                return True
    return False


def safe_shutdown(reason, event=None, advice="すぐに充電してください"):
    """ポンプを止め、記録を閉じてから電源を切る。切れなければ、そのわけを latest_system["shutdown"] に入れる。
    電源を切る命令が通ると、終了の途中で届く SIGTERM で PiSugar の出力も遅れて切る（下の 2-6 の on_sigterm）"""
    global _shutdown_started
    print(f"[電源] {reason}ので、安全に電源を切ります")
    measure_runner.cancel("電源を切るため", wait=True)  # 測定中なら中止の目印を入れて止める（2-7）
    pump.set(False)
    recorder.write(latest_sensor_values["data"], event=event or f"電池が少ないので停止（{reason}）")
    recorder.stop()
    try:
        os.remove(LOW_BATTERY_TEST_FLAG)  # 試験の印は、切る前に消しておく
    except OSError:
        pass
    _shutdown_started = True  # 命令より先に立てる（命令が通るとすぐ SIGTERM が来ることがあるため）
    try:
        r = subprocess.run(SHUTDOWN_CMD, capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            latest_system["shutdown"] = f"{reason}ので、電源を切っています"
            return True
        err = (r.stderr or r.stdout).strip()
    except (OSError, subprocess.SubprocessError) as e:
        err = str(e)
    _shutdown_started = False
    latest_system["shutdown"] = f"{reason}ので電源を切ろうとしましたが、できませんでした（{err}）。{advice}"
    print(f"[電源] {latest_system['shutdown']}")
    return False


def update_system():
    global _last_shutdown_check
    now = time.time()
    latest_system["throttled"] = read_throttled()
    if now - _last_shutdown_check >= SHUTDOWN_CHECK_EVERY_S or latest_system["can_shutdown"] is None:
        latest_system["can_shutdown"] = check_can_shutdown()
        _last_shutdown_check = now
    b = latest_battery
    limit = LOW_BATTERY_V_PUMP if pump.on else LOW_BATTERY_V
    test = os.path.exists(LOW_BATTERY_TEST_FLAG)
    latest_system["low_battery_test"] = test
    low = test or (b["available"] and not b["plugged"] and b["voltage"] is not None and b["voltage"] < limit)
    if not low:
        latest_system["low_battery_count"] = 0
        if b["plugged"]:
            latest_system["shutdown"] = ""  # 充電器につないだら、切れなかったときの知らせを消す
    else:
        latest_system["low_battery_count"] += 1
        # 切れなかったときは、設定が済んだのを確かめてから（can_shutdown が True になってから）もう一度試す
        retry_ok = not latest_system["shutdown"] or latest_system["can_shutdown"]
        if latest_system["low_battery_count"] >= LOW_BATTERY_COUNT and not _shutdown_started and retry_ok:
            safe_shutdown(f"試験の印（{LOW_BATTERY_TEST_FLAG}）があった" if test
                          else f"電池が {b['voltage']:.2f} V まで下がった")
    latest_system["timestamp"] = now

# =========================================================
# 2-6. 【追加】PiSugar 3 の電源ボタンの長押しで、安全に電源を切る
# =========================================================
# PiSugar 3 の「ソフトシャットダウン」（0x03 の bit4）を入れると、電源ボタンを2秒以上長押ししても電気はすぐには
# 切れず、0x03 の bit3 に「長押しされた」印が立つ。それを1秒ごとに見て、電池が減ったときと同じ流れで止める。
# - ソフトシャットダウンは PiSugar を入れ直すと切れた状態に戻るので、切れていたら入れ直す
# - 自分で電源を切る命令を出したときは、終了の途中で届く SIGTERM で、PISUGAR_CUTOFF_DELAY_S 秒後に
#   PiSugar の出力（5V）も切る（先に 0x09 に秒数、次に 0x02 の bit5 を 0。Pi が止まったあと電池が減り続けないように）
# - それ以外の SIGTERM（手で再起動・手で poweroff・server.py の入れ替え）のときはソフトシャットダウンを切って、
#   Pi が止まったあとはボタンの長押しで今までどおりすぐ切れるようにする
# - Pi が固まって長押しが効かないときは、PiSugar のリセットボタンで切る
PISUGAR_BUTTON_POLL_S = 1.0     # 長押しの印を見る間隔（秒）
PISUGAR_CUTOFF_DELAY_S = 40     # 電源を切る命令のあと、PiSugar の出力を切るまで（秒）。Pi の終了は 10〜20 秒
_soft_given_up = False          # ボタンで止められなかったら、ソフトシャットダウンを入れ直さない


def pisugar_write(changes):
    """PiSugar 3 のレジスタを書く。changes は [(番地, 立てるビット, 消すビット) または (番地, 値)] の並び。
    書き込み保護（0x0B）が掛かっていたら外し、書いたあとで元に戻す"""
    from smbus2 import SMBus
    with SMBus(1) as bus:
        was_writable = bus.read_byte_data(PISUGAR_ADDR, 0x0B) == 1
        if not was_writable:
            bus.write_byte_data(PISUGAR_ADDR, 0x0B, 0x29)
        try:
            for ch in changes:
                if len(ch) == 2:
                    bus.write_byte_data(PISUGAR_ADDR, ch[0], ch[1])
                else:
                    reg, set_mask, clear_mask = ch
                    v = bus.read_byte_data(PISUGAR_ADDR, reg)
                    new = (v & ~clear_mask & 0xFF) | set_mask
                    if new != v:
                        bus.write_byte_data(PISUGAR_ADDR, reg, new)
        finally:
            if not was_writable:
                bus.write_byte_data(PISUGAR_ADDR, 0x0B, 0x00)


def read_ctr2():
    from smbus2 import SMBus
    with SMBus(1) as bus:
        return bus.read_byte_data(PISUGAR_ADDR, 0x03)


def button_tick():
    """1回分：ソフトシャットダウンが切れていたら入れ、長押しの印があれば安全に止める"""
    global _soft_given_up
    try:
        ctr2 = read_ctr2()
        if not ctr2 & 0x10:
            if _soft_given_up:
                latest_system["soft_shutdown"] = False
                return
            pisugar_write([(0x03, 0x10, 0x08)])  # 入れるときに古い印も消す
            ctr2 = read_ctr2()
        latest_system["soft_shutdown"] = bool(ctr2 & 0x10)
        latest_system["button_message"] = ""
        if (ctr2 & 0x18) == 0x18 and not _shutdown_started:  # bit4（設定）と bit3（印）が両方立っている
            pisugar_write([(0x03, 0, 0x08)])     # 印を消す
            if not safe_shutdown("電源ボタンが長押しされた", event="電源ボタンで停止",
                                 advice="もう一度長押しすると、すぐに電源が切れます"):
                _soft_given_up = True
                pisugar_write([(0x03, 0, 0x10)])  # 次の長押しは今までどおりすぐ切れるようにする
                latest_system["soft_shutdown"] = False
    except Exception as e:  # PiSugar が読めない・smbus2 が無い など
        message = f"電源ボタンの設定ができません（{e}）"
        if message != latest_system["button_message"]:
            print(f"[電源] {message}")
        latest_system["soft_shutdown"] = False
        latest_system["button_message"] = message


def button_loop():
    while True:
        button_tick()
        time.sleep(PISUGAR_BUTTON_POLL_S if latest_system["soft_shutdown"] else 10)


def pisugar_on_exit():
    """server.py が SIGTERM で終わるとき。自分で電源を切る途中なら PiSugar の出力を遅れて切り、
    そうでなければソフトシャットダウンを切る"""
    try:
        if _shutdown_started:
            pisugar_write([(0x09, PISUGAR_CUTOFF_DELAY_S), (0x02, 0, 0x20)])
            print(f"[電源] {PISUGAR_CUTOFF_DELAY_S} 秒後に PiSugar の電源も切ります")
        else:
            pisugar_write([(0x03, 0, 0x10)])
    except Exception as e:
        print(f"[電源] 終わるときに PiSugar を設定できませんでした（{e}）")


def on_sigterm(signum, frame):
    pisugar_on_exit()
    raise SystemExit(0)

# =========================================================
# 2-7. 【追加】吸い取り式の測定の流れ（連携まとめ「測定の流れ（吸い取り式）」の phase）
# =========================================================
# /plot の「測定スタート」（POST /measure/start）で prepare → baseline → sample → recover → analyzing と自動で進む。
# - ポンプは測定中ずっと回し（強さは今の設定）、終わったら止める
# - 段階が変わるたびに、記録中の CSV に目印（測定開始・基準開始・くわえた・離した・測定終了）を入れる
# - 記録していなければ条件名で記録を始め、終わったら閉じる（記録中なら続けたまま）
# - 結果（特徴量）は experiments/measure_runs.jsonl に1回1行で残す
# あとで Supabase とつなぐときは、この phase と phase_ends_at をそのまま measurements に書く。
MEASURE_PHASES = [  # (phase, 秒, 画面の案内, 始まりに CSV に入れる目印)
    ("prepare", 60, "口を閉じて、鼻で呼吸して待ってください", "測定開始"),
    ("baseline", 5, "もうすぐです", "基準開始"),
    ("sample", 25, "ストローを軽くくわえてください（吹かない）", "くわえた"),
    ("recover", 30, "離してください", "離した"),
]
MEASURE_SHORT_SECONDS = {"prepare": 10, "baseline": 5, "sample": 10, "recover": 10}  # 流れだけ試すとき（"short": true）
MEASURE_BASE_WINDOW_S = 10  # くわえる前の何秒を基準にするか（prepare の終わり＋baseline。1周 約4.6秒なので2回分ほど）
MEASURE_LAG_S = 5           # 離したあと何秒までを「くわえている間」に入れるか（センサーの反応が遅れるため）
MEASURE_RECOVERED = 0.9     # 320℃ の値が基準のこの割合まで戻ったら「戻った」
MEASURE_RUNS_FILE = os.path.join(EXPERIMENT_DIR, "measure_runs.jsonl")
AI_TEMP = HEATER_TEMPS[AI_PROFILE]


def compute_measure_features(samples, t_sample, t_recover, t_end):
    """samples は [(時刻, 絶対湿度, {ヒーター温度: ガス抵抗})]。
    基準 = くわえる前 MEASURE_BASE_WINDOW_S 秒の中央値。反応 = くわえている間（離して MEASURE_LAG_S 秒まで）の一番低い値。
    比 = 反応 ÷ 基準（1 より小さいほど反応が大きい）。戻るまで = 離してから 320℃ が基準の 90% に戻るまでの秒数"""
    base = [s for s in samples if t_sample - MEASURE_BASE_WINDOW_S <= s[0] < t_sample]
    resp = [s for s in samples if t_sample <= s[0] < t_recover + MEASURE_LAG_S]
    ratio, base_gas = {}, {}
    for temp in HEATER_TEMPS:
        b = [s[2][temp] for s in base if s[2].get(temp)]
        r = [s[2][temp] for s in resp if s[2].get(temp)]
        base_gas[temp] = median(b) if b else None
        ratio[str(temp)] = round(min(r) / base_gas[temp], 3) if b and r else None
    ah_b = [s[1] for s in base if s[1] is not None]
    ah_r = [s[1] for s in resp if s[1] is not None]
    ah_base = round(median(ah_b), 2) if ah_b else None
    recover_s = None
    resp_ai = [s for s in resp if s[2].get(AI_TEMP)]
    lowest = min(resp_ai, key=lambda s: s[2][AI_TEMP]) if resp_ai else None
    # 320℃ が基準の 90% より下がったときだけ「戻るまで」を出す（下がっていなければ、戻る時間は意味がない）
    if base_gas[AI_TEMP] and lowest and lowest[2][AI_TEMP] < MEASURE_RECOVERED * base_gas[AI_TEMP]:
        t_min = lowest[0]
        for s in samples:
            g = s[2].get(AI_TEMP)
            if max(t_recover, t_min) < s[0] <= t_end and g and g >= MEASURE_RECOVERED * base_gas[AI_TEMP]:
                recover_s = round(s[0] - t_recover, 1)
                break
    quality = "ok" if base and len(resp) >= 3 else ("no_baseline" if not base else "few_samples")
    return {"ratio": ratio, "ratio_320": ratio[str(AI_TEMP)],
            "base_gas_320": round(base_gas[AI_TEMP]) if base_gas[AI_TEMP] else None,
            "ah_base": ah_base, "ah_rise": round(max(ah_r) - ah_base, 2) if ah_b and ah_r else None,
            "recover_s": recover_s, "n_base": len(base), "n_sample": len(resp), "quality": quality}


class MeasureRunner:
    """測定を1回ずつ進める。同時に2つは動かさない"""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.cancel_reason = ""
        self.thread = None
        self.samples = []
        self.state = {"running": False, "phase": None, "phase_index": 0, "phase_count": len(MEASURE_PHASES) + 1,
                      "phase_ends_at": None, "guide": "", "label": "", "started_at": None, "total_s": 0,
                      "short": False, "result": None, "message": ""}

    def status(self):
        with self.lock:
            s = dict(self.state)
        now = time.time()
        s["remaining_s"] = round(max(0.0, s["phase_ends_at"] - now), 1) if s["running"] and s["phase_ends_at"] else None
        s["elapsed_s"] = round(now - s["started_at"], 1) if s["running"] and s["started_at"] else None
        return s

    def add_sample(self, data):
        """計測ループから、1周ごとに呼ばれる。測定中だけためる"""
        if not self.state["running"]:
            return
        scan = {x["temp"]: x["gas"] for x in data.get("heater_scan", [])}
        with self.lock:
            self.samples.append((time.time(), data.get("absolute_humidity"), scan))

    def start(self, label, short=False):
        seconds = [MEASURE_SHORT_SECONDS[p] if short else sec for p, sec, _, _ in MEASURE_PHASES]
        with self.lock:
            if self.state["running"]:
                raise RuntimeError("測定中です。終わるか中止してから、もう一度押してください。")
            self.cancel_event.clear()
            self.cancel_reason = ""
            self.samples = []
            self.state.update(running=True, phase="starting", phase_index=0, phase_ends_at=None, guide="",
                              label=label, started_at=time.time(), total_s=sum(seconds), short=short,
                              result=None, message="")
        own_recording = False
        try:
            if not recorder.status()["recording"]:
                recorder.start(label)
                own_recording = True
        except Exception as e:
            with self.lock:
                self.state.update(running=False, phase="error", message=f"記録を始められませんでした（{e}）")
            raise RuntimeError(f"記録を始められませんでした（{e}）")
        self.thread = threading.Thread(target=self._run, args=(seconds, own_recording), daemon=True)
        self.thread.start()

    def cancel(self, reason="中止しました", wait=False):
        with self.lock:
            if not self.state["running"]:
                return False
            self.cancel_reason = reason
        self.cancel_event.set()
        if wait and self.thread:
            self.thread.join(timeout=3)
        return True

    def _run(self, seconds, own_recording):
        times = {}
        try:
            pump.set(True)
            for i, ((phase, _, guide, event), sec) in enumerate(zip(MEASURE_PHASES, seconds)):
                times[phase] = time.time()
                with self.lock:
                    self.state.update(phase=phase, phase_index=i + 1, phase_ends_at=times[phase] + sec, guide=guide)
                recorder.write(latest_sensor_values["data"], event=event)
                if self.cancel_event.wait(sec):
                    pump.set(False)
                    recorder.write(latest_sensor_values["data"], event=f"測定中止（{self.cancel_reason}）")
                    self._finish(own_recording, "canceled", f"測定を中止しました（{self.cancel_reason}）")
                    return
            t_end = time.time()
            with self.lock:
                self.state.update(phase="analyzing", phase_index=len(MEASURE_PHASES) + 1, phase_ends_at=None,
                                  guide="判定しています")
                samples = list(self.samples)
            pump.set(False)
            features = compute_measure_features(samples, times["sample"], times["recover"], t_end)
            recorder.write(latest_sensor_values["data"], event="測定終了")
            self._save(features, seconds)
            with self.lock:
                self.state["result"] = features
            self._finish(own_recording, "done", "測定が終わりました")
        except Exception as e:
            print(f"[測定] エラー: {e}")
            pump.set(False)
            self._finish(own_recording, "error", f"測定の途中でエラーになりました（{e}）")

    def _save(self, features, seconds):
        try:
            os.makedirs(EXPERIMENT_DIR, exist_ok=True)
            line = {"time": datetime.now().isoformat(timespec="seconds"), "label": self.state["label"],
                    "csv": recorder.status()["file"], "device_id": DEVICE_ID, "pump_power": pump.power,
                    "seconds": dict(zip([p[0] for p in MEASURE_PHASES], seconds)), "features": features}
            with open(MEASURE_RUNS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[測定] 結果を保存できませんでした: {e}")

    def _finish(self, own_recording, phase, message):
        if own_recording:
            recorder.stop()
        with self.lock:
            self.state.update(running=False, phase=phase, phase_ends_at=None, guide="", message=message)
        print(f"[測定] {message}")


measure_runner = MeasureRunner()
"""
# =========================================================
# 3. バックグラウンド自動計測ループ (2秒おき)
# =========================================================
def sensor_loop():
    global latest_ai_result
    print("バックグラウンド自動計測を開始しました（2秒間隔）")

    while True:
        if sensor and sensor.get_sensor_data() and sensor.data.heat_stable:
            temp = float(sensor.data.temperature)
            hum = float(sensor.data.humidity)
            gas = float(sensor.data.gas_resistance)

            # --- AIによるにおいの判定 ---
            input_data = pd.DataFrame([[temp, hum, gas]], columns=["Temperature", "Humidity", "Gas"])
            prediction = model.predict(input_data)
            detected_smell = str(prediction[0])

            # 検出されたにおいに合わせてアドバイスメッセージを変更
            if detected_smell == "normal_breath":
                advice_message = "においの問題はありません。正常な状態です！"
            elif detected_smell == "alcohol_breath":
                advice_message = "アルコールのにおいを検知しました。水分を多めに摂ることをおすすめします。"
            elif detected_smell == "tabacco_breath":
                advice_message = "タバコのにおいを検知しました。においケアスプレーやガムなどを活用してみましょう。"
            elif detected_smell == "foodsmell_breath":
                advice_message = "食べ物の強いにおいを検知しました。歯磨きやマウスウォッシュが効果的です。"
            else:
                advice_message = f"においを検知しました: {detected_smell}"

            # ラズパイの画面にログを自動出力
            print(f"[AI自動計測] 温:{temp:.1f}℃ 湿:{hum:.1f}% ガス:{gas:.1f}Ω -> 判定: 【 {detected_smell} 】")

            # --- 外部からいつでも見れるように最新データを記憶 ---
            # アプリ側のJSON構造仕様を厳守する
            latest_ai_result = {
                "success": True,
                "data": {
                    "rawOhms": float(gas),
                    "score": 100,  # 互換性維持のため残しますが、アプリ側ではもう使いません
                    "status": detected_smell,
                    "message": advice_message,
                    "timestamp": int(time.time())
                }
            }

        else:
            # センサーが準備中の時
            latest_ai_result = {
                "success": False,
                "data": {
                    "rawOhms": 0.0,
                    "score": 0,
                    "status": "準備中",
                    "message": "センサーが準備中、または読み取りエラーです。",
                    "timestamp": int(time.time())
                }
            }

        time.sleep(2)
"""
# =========================================================
# 3. バックグラウンド自動計測ループ (2秒おき)
# =========================================================
# 【追加】絶対湿度（空気1 m³あたりの水の量）
def absolute_humidity(temp_c, rh):
    """温度（℃）と湿度（%RH）から絶対湿度（g/m³）を出す（Magnus の式）

    湿度（%）はセンサーの温度が基準なので、ヒーターでチップが温まると低く出る。
    絶対湿度は水の量そのものなので、チップが温まっていても息と湯気などを比べやすい。
    """
    svp = 6.112 * math.exp(17.62 * temp_c / (243.12 + temp_c))  # 飽和水蒸気圧（hPa）
    return 216.7 * (rh / 100 * svp) / (273.15 + temp_c)


# 【追加】ヒーター温度を順番に切り替えながら、全部の温度で1回ずつ測る
def scan_heater_profiles():
    """{ヒーター番号: その温度で測ったデータ} を返す

    bme680 ライブラリの get_sensor_data() は、計測を始めてから約0.1秒しか待たないので、
    加熱(150ms)＋計測が終わる前にあきらめて「1つ前に始めた計測」の結果を返す。
    そこで結果は、データと一緒に記録される gas_index
    （実際に使われたヒーター番号。データシート 5.3.6.4）で振り分ける。
    """
    results = {}
    # 320℃（AI用）から始めて、最後にもう一度320℃で計測を始める。
    # 最後の計測は、その前に始めた380℃の結果を受け取るためのもので、
    # 次の回のAI用の計測の直前の加熱を、今までと同じ320℃にする役目もある。
    # （各回の最初に返ってくる「前の回の最後の320℃」は、次の320℃の結果で上書きされる）
    order = [AI_PROFILE] + [i for i in range(len(HEATER_TEMPS)) if i != AI_PROFILE] + [AI_PROFILE]
    for idx in order:
        sensor.select_gas_heater_profile(idx)
        if sensor.get_sensor_data():
            results[sensor.data.gas_index] = copy.copy(sensor.data)
        time.sleep(HEATER_DURATION / 1000 + 0.08)  # 加熱と計測が終わるのを待ってから次の温度へ
    return results


def sensor_loop():
    global latest_ai_result, latest_sensor_values
    print("バックグラウンド自動計測を開始しました（ヒーター10段階を測って2秒休む、のくり返し）")

    while True:
        try:
            # 【変更】ヒーター温度を10段階に切り替えて測る（AIの判定には320℃の値を使う）
            scan_start = time.time()
            scan = scan_heater_profiles()
            scan_seconds = time.time() - scan_start
            d = scan.get(AI_PROFILE)  # 320℃で測ったデータ（中身は今までの sensor.data と同じ）
            got_data = d is not None
            if got_data and d.heat_stable:
                temp = float(d.temperature)
                hum = float(d.humidity)
                gas = float(d.gas_resistance)

                # --- AIによるにおいの判定（古い3項目形式） ---
                input_data = pd.DataFrame([[temp, hum, gas]], columns=["Temperature", "Humidity", "Gas"])
                prediction = model.predict(input_data)
                detected_smell = str(prediction[0])

                # 検出されたにおいに合わせてアドバイスメッセージを変更
                if detected_smell == "normal_breath":
                    advice_message = "においの問題はありません。正常な状態です！"
                elif detected_smell == "alcohol_breath":
                    advice_message = "アルコールのにおいを検知しました。水分を多めに摂ることをおすすめします。"
                elif detected_smell == "tabacco_breath":
                    advice_message = "タバコのにおいを検知しました。においケアスプレーやガムなどを活用してみましょう。"
                elif detected_smell == "foodsmell_breath":
                    advice_message = "食べ物の強いにおいを検知しました。歯磨きやマウスウォッシュが効果的です。"
                else:
                    advice_message = f"においを検知しました: {detected_smell}"

                # ラズパイの画面にログを自動出力
                print(f"[AI自動計測] 温:{temp:.1f}℃ 湿:{hum:.1f}% ガス:{gas:.1f}Ω -> 判定: 【 {detected_smell} 】")

                # --- 外部からいつでも見れるように最新データを記憶 ---
                latest_ai_result = {
                    "success": True,
                    "data": {
                        "rawOhms": float(gas),
                        "score": 100,
                        "status": detected_smell,
                        "message": advice_message,
                        "timestamp": int(time.time())
                    }
                }

            else:
                # センサーが準備中の時
                latest_ai_result = {
                    "success": False,
                    "data": {
                        "rawOhms": 0.0,
                        "score": 0,
                        "status": "準備中",
                        "message": "センサーが準備中、または読み取りエラーです。",
                        "timestamp": int(time.time())
                    }
                }

            # --- 【追加】/plot 用に、センサーから取得した値をすべて記憶 ---
            # 温度・湿度・気圧はヒーターが安定していなくても読めるので毎回記憶する
            # （ガス抵抗値はヒーター安定時のみ有効なので、それ以外は None）
            if got_data:
                latest_sensor_values = {
                    "success": True,
                    "data": {
                        "temperature": float(d.temperature),   # 温度（℃）
                        "humidity": float(d.humidity),         # 湿度（%RH）
                        "absolute_humidity": round(absolute_humidity(float(d.temperature), float(d.humidity)), 2),  # 絶対湿度（g/m³）
                        "pressure": float(d.pressure),         # 気圧（hPa）
                        "gas": float(d.gas_resistance) if d.heat_stable else None,  # 320℃のガス抵抗値（Ω）
                        "heat_stable": bool(d.heat_stable),    # ヒーターが目標温度に達したか
                        "sensor_status": int(d.status),        # 状態ビット（new_data / gas_valid / heat_stab）
                        "gas_index": int(d.gas_index),         # 使ったヒーター設定の番号
                        "meas_index": int(d.meas_index),       # 計測の番号
                        # 【追加】ヒーター温度ごとのガス抵抗値（測れなかった・ヒーターが安定しなかった温度は None）
                        "heater_scan": [
                            {"temp": heater_temp,
                             "gas": float(scan[i].gas_resistance) if i in scan and scan[i].heat_stable else None}
                            for i, heater_temp in enumerate(HEATER_TEMPS)
                        ],
                        "scan_seconds": round(scan_seconds, 2),  # 10段階を測るのにかかった時間（秒）
                        "timestamp": int(time.time())
                    }
                }
                recorder.write(latest_sensor_values["data"])  # 【追加】実験の記録中ならCSVに1行書く
                measure_runner.add_sample(latest_sensor_values["data"])  # 【追加】測定中なら値をためる（2-7）
            else:
                latest_sensor_values = {
                    "success": False,
                    "data": {
                        "timestamp": int(time.time())
                    }
                }

        except Exception as e:
            print(f"【⚠️ 計測ループ内でエラー発生】: {e}")

        time.sleep(2)
# =========================================================
# 4. 外部からリクエストが来たら「即答」するAPI
# =========================================================
@app.route('/measure', methods=['GET'])
def get_latest_measurement():
    return jsonify(with_device_id(latest_ai_result)),200  # 【変更】device_id を追加

# 【追加】/plot 用：センサーから取得した全ての値を返す
@app.route('/sensor', methods=['GET'])
def get_all_sensor_values():
    return jsonify(with_device_id(latest_sensor_values)), 200

# 【追加】電池残量（PiSugar 3）。BATTERY_INTERVAL_S 秒ごとに読んだ最新の値を返す
@app.route('/battery', methods=['GET'])
def get_battery():
    return jsonify({"success": latest_battery["available"], "data": dict(latest_battery, device_id=DEVICE_ID)}), 200

# 【追加】CPU の温度、電圧の低下や熱で遅くなったか、電池が減ったときの自動停止の様子
@app.route('/system', methods=['GET'])
def get_system():
    data = dict(latest_system, cpu_temp=read_cpu_temp(), cpu_temp_warn=CPU_TEMP_WARN_C,
                throttled_text=describe_throttled(latest_system["throttled"]),
                low_battery_v=LOW_BATTERY_V, low_battery_v_pump=LOW_BATTERY_V_PUMP,
                low_battery_count_limit=LOW_BATTERY_COUNT, device_id=DEVICE_ID)
    return jsonify({"success": True, "data": data}), 200

# =========================================================
# 4-2. 【追加】実験用：ポンプのON/OFFと、CSVの記録
# =========================================================
def from_internet():
    """ngrok 経由（インターネット側）からのアクセスか。ngrok は X-Forwarded-For を付ける"""
    return "X-Forwarded-For" in request.headers


def deny_internet():
    return jsonify({"success": False, "message": "この操作は、ラズパイと同じネットワークからだけできます。"}), 403


@app.route('/pump', methods=['GET'])
def pump_status():
    return jsonify({"success": True, "on": pump.on, "power": pump.power}), 200


# 【追加】ポンプの強さ（%）を変えて device.json に保存する。例: {"percent": 40}
@app.route('/pump/power', methods=['POST'])
def pump_power():
    if from_internet():
        return deny_internet()
    body = request.get_json(silent=True) or {}
    try:
        percent = int(body.get("percent"))
    except (TypeError, ValueError):
        percent = 0
    if not 1 <= percent <= 100:
        return jsonify({"success": False, "message": "強さは 1〜100 の数（%）で入れてください。"}), 400
    pump.set_power(percent)
    recorder.write(latest_sensor_values["data"], event=f"ポンプ強さ{percent}%")
    try:
        save_pump_power(percent)
    except (OSError, ValueError) as e:
        return jsonify({"success": False, "on": pump.on, "power": pump.power,
                        "message": f"強さは変えましたが、device.json に保存できませんでした: {e}"}), 500
    return jsonify({"success": True, "on": pump.on, "power": pump.power}), 200


@app.route('/pump/<state>', methods=['POST'])
def pump_switch(state):
    if from_internet():
        return deny_internet()
    if state not in ("on", "off"):
        return jsonify({"success": False, "message": "on か off を指定してください。"}), 404
    pump.set(state == "on")
    recorder.write(latest_sensor_values["data"], event="ポンプON" if pump.on else "ポンプOFF")
    return jsonify({"success": True, "on": pump.on, "power": pump.power}), 200


@app.route('/record/status', methods=['GET'])
def record_status():
    return jsonify(dict(recorder.status(), success=True, pump=pump.on, pump_power=pump.power)), 200


@app.route('/record/start', methods=['POST'])
def record_start():
    if from_internet():
        return deny_internet()
    body = request.get_json(silent=True) or {}
    label = str(body.get("label") or "").strip()
    if not label:
        return jsonify({"success": False, "message": "条件名を入れてください。"}), 400
    try:
        name = recorder.start(label)
    except RuntimeError as e:
        return jsonify({"success": False, "message": str(e)}), 409
    print(f"[実験] 記録開始: {name}")
    return jsonify({"success": True, "file": name}), 200


@app.route('/record/stop', methods=['POST'])
def record_stop():
    if from_internet():
        return deny_internet()
    name = recorder.stop()
    if name is None:
        return jsonify({"success": False, "message": "記録していません。"}), 409
    print(f"[実験] 記録終了: {name}")
    return jsonify({"success": True, "file": name}), 200


@app.route('/record/mark', methods=['POST'])
def record_mark():
    if from_internet():
        return deny_internet()
    body = request.get_json(silent=True) or {}
    event = str(body.get("event") or "").strip()[:40]
    if not event:
        return jsonify({"success": False, "message": "目印の名前を入れてください。"}), 400
    if not recorder.write(latest_sensor_values["data"], event=event):
        return jsonify({"success": False, "message": "記録していません。先に記録を開始してください。"}), 409
    return jsonify({"success": True, "event": event}), 200


@app.route('/measure/start', methods=['POST'])
def measure_start():
    """【追加】吸い取り式の測定を始める（2-7）。例: {"label": "歯みがき前_P01_1回目", "short": false}"""
    if from_internet():
        return deny_internet()
    body = request.get_json(silent=True) or {}
    label = str(body.get("label") or "").strip() or "測定"
    try:
        measure_runner.start(label, short=bool(body.get("short")))
    except RuntimeError as e:
        return jsonify({"success": False, "message": str(e)}), 409
    print(f"[測定] 開始: {label}{'（短い版）' if body.get('short') else ''}")
    return jsonify({"success": True, "data": measure_runner.status()}), 200


@app.route('/measure/cancel', methods=['POST'])
def measure_cancel():
    if from_internet():
        return deny_internet()
    if not measure_runner.cancel("中止ボタン", wait=True):
        return jsonify({"success": False, "message": "測定していません。"}), 409
    return jsonify({"success": True, "data": measure_runner.status()}), 200


@app.route('/measure/status', methods=['GET'])
def measure_status():
    """【追加】測定の段階・残り秒数・案内・前回の結果（2-7）"""
    return jsonify({"success": True, "data": dict(measure_runner.status(), device_id=DEVICE_ID)}), 200


@app.route('/record/files', methods=['GET'])
def record_files():
    if from_internet():
        return deny_internet()
    files = []
    if os.path.isdir(EXPERIMENT_DIR):
        for name in sorted(os.listdir(EXPERIMENT_DIR), reverse=True):
            if name.endswith(".csv"):
                files.append({"name": name, "bytes": os.path.getsize(os.path.join(EXPERIMENT_DIR, name))})
    return jsonify({"success": True, "files": files[:30]}), 200


@app.route('/record/files/<name>', methods=['GET'])
def record_download(name):
    if from_internet():
        return deny_internet()
    return send_from_directory(EXPERIMENT_DIR, name, as_attachment=True)

# =========================================================
# 5. 【追加】ブラウザで開くとシリアルプロッタになる画面
# =========================================================

# 5. 改良版シリアルプロッタ画面（/plot）：センサーの値をすべてグラフ表示
@app.route('/', methods=['GET'])
@app.route('/plot', methods=['GET'])
def index():
    return """
    <!DOCTYPE html>
    <html lang="ja">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>AIシリアルプロッタ</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; padding: 20px; }
            .container { max-width: 850px; margin: 0 auto; }
            .panel { background: #1e293b; padding: 20px; border-radius: 8px; margin-bottom: 15px; }
            .status { font-size: 2.2rem; font-weight: bold; color: #38bdf8; margin: 5px 0; }
            .message { color: #94a3b8; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 15px; margin-bottom: 15px; }
            .card { background: #1e293b; padding: 15px; border-radius: 8px; min-width: 0; }
            .card-title { color: #94a3b8; font-size: 0.9rem; }
            .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }
            .value { font-size: 1.6rem; font-weight: bold; margin: 4px 0 8px; }
            .unit { font-size: 0.9rem; font-weight: normal; color: #94a3b8; margin-left: 4px; }
            .chart-box { position: relative; height: 180px; }
            .details { display: flex; flex-wrap: wrap; gap: 6px 20px; color: #94a3b8; font-size: 0.9rem; }
            .details b { color: #f8fafc; }
            .section-title { color: #94a3b8; font-size: 0.9rem; }
            .note { color: #94a3b8; font-size: 0.8rem; margin: 2px 0 8px; }
            .scan-box { position: relative; height: 220px; margin-bottom: 15px; }
            .mini-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; }
            .mini { background: #0f172a; border-radius: 6px; padding: 8px; min-width: 0; }
            .mini-title { color: #94a3b8; font-size: 0.8rem; }
            .mini-value { font-size: 1rem; font-weight: bold; margin: 2px 0 4px; }
            .mini-box { position: relative; height: 80px; }
            .exp-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 10px; }
            .exp-row .k { color: #94a3b8; font-size: 0.9rem; min-width: 5em; }
            .btn { font: inherit; font-size: 0.9rem; padding: 6px 12px; border-radius: 6px; border: 1px solid #475569; background: #334155; color: #f8fafc; cursor: pointer; }
            .btn:hover { background: #3f4f66; }
            .btn.primary { background: #38bdf8; border-color: #38bdf8; color: #0f172a; font-weight: bold; }
            .btn.stop { background: #f87171; border-color: #f87171; color: #0f172a; font-weight: bold; }
            .inp { font: inherit; font-size: 0.9rem; padding: 6px 8px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; flex: 1 1 160px; min-width: 0; }
            .inp:disabled { opacity: 0.6; }
            .state-on { color: #4ade80; font-weight: bold; }
            .state-off { color: #94a3b8; }
            .rec-on { color: #f87171; font-weight: bold; }
            #expMsg { color: #fbbf24; font-size: 0.85rem; min-height: 1.2em; margin-top: 8px; }
            #files a { color: #38bdf8; font-size: 0.85rem; word-break: break-all; }
            .guide { font-size: 1.4rem; font-weight: bold; color: #fbbf24; margin: 12px 0 4px; }
            .bar { height: 8px; background: #0f172a; border-radius: 4px; overflow: hidden; margin: 8px 0; }
            .bar div { height: 100%; width: 0; background: #38bdf8; transition: width 0.5s; }
            .btn:disabled { opacity: 0.5; cursor: default; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="panel">
                <h2>👃 においAI シリアルプロッタ</h2>
                <div class="status" id="status">接続中...</div>
                <div class="message" id="message">データを読み込んでいます...</div>
                <div class="message" id="battery">電池：読み込み中...</div>
                <div class="message" id="system">CPU：読み込み中...</div>
            </div>
            <!-- 【追加】吸い取り式の測定（2-7） -->
            <div class="panel">
                <div class="section-title">測定（吸い取り式・約2分）</div>
                <div class="note">条件名は下の「実験」の欄を使います（空なら「測定」）。記録していなければその条件名で記録を始め、終わったら閉じます。ポンプは測定中ずっと回り、終わると止まります</div>
                <div class="exp-row">
                    <button class="btn primary" id="measBtn" onclick="startMeasure(false)">測定スタート</button>
                    <button class="btn" id="measShortBtn" onclick="startMeasure(true)">流れだけ試す（約35秒）</button>
                    <button class="btn stop" onclick="cancelMeasure()">中止</button></div>
                <div class="guide" id="measGuide">—</div>
                <div class="message" id="measPhase"></div>
                <div class="bar"><div id="measBar"></div></div>
                <div class="message" id="measResult"></div>
            </div>
            <!-- 【追加】実験（ポンプと記録） -->
            <div class="panel">
                <div class="section-title">実験（ポンプと記録）</div>
                <div class="exp-row"><span class="k">ポンプ</span><b id="pumpState" class="state-off">—</b>
                    <button class="btn" onclick="setPump('on')">ON</button>
                    <button class="btn" onclick="setPump('off')">OFF</button></div>
                <div class="exp-row"><span class="k">強さ</span>
                    <input class="inp" id="pumpPower" type="number" min="1" max="100" step="5" style="flex: 0 0 5em">
                    <span class="message">%</span>
                    <button class="btn" onclick="setPower()">変える</button></div>
                <div class="note">ON にすると 0% から約__SOFT_START__秒かけてこの強さまで上がります。変えた強さは device.json に保存され、次に起動したときも同じ強さで回ります</div>
                <div class="exp-row"><span class="k">条件名</span>
                    <input class="inp" id="label" placeholder="例: 乾燥あり_P01_1回目">
                    <button class="btn primary" id="recBtn" onclick="toggleRecord()">記録開始</button></div>
                <div class="exp-row"><span class="k">記録</span><span id="recState" class="state-off">記録していません</span></div>
                <div class="exp-row"><span class="k">目印</span>
                    <button class="btn" onclick="mark('基準開始')">基準開始</button>
                    <button class="btn" onclick="mark('くわえた')">くわえた</button>
                    <button class="btn" onclick="mark('離した')">離した</button>
                    <button class="btn" onclick="mark('見本を入れた')">見本を入れた</button>
                    <input class="inp" id="eventText" placeholder="自由に入力">
                    <button class="btn" onclick="mark(document.getElementById('eventText').value)">目印を記録</button></div>
                <div class="exp-row"><span class="k">ファイル</span><span id="files" class="message">—</span></div>
                <div id="expMsg"></div>
            </div>
            <!-- 値ごとのカード（数値＋グラフ）は下の SERIES から自動で作る -->
            <div class="grid" id="cards"></div>
            <div class="note">湿度（%）はセンサーの温度が基準なので、ヒーターでチップが温まると低く出ます。息と湯気などを比べるときは、絶対湿度（g/m³）を見てください（部屋 25℃・50% で約11.5、口から出た直後の息で約40）</div>
            <!-- 【追加】ヒーター温度ごとのガス抵抗値 -->
            <div class="panel">
                <div class="section-title">ヒーター温度ごとのガス抵抗値（10段階）</div>
                <div class="note">最新の計測。横軸がヒーター温度、縦軸は対数目盛りです。においの種類によって、この形が変わることがあります</div>
                <div class="scan-box"><canvas id="scanChart"></canvas></div>
                <div class="note">温度ごとの変化（縦軸の範囲はグラフごとに違います）</div>
                <div class="mini-grid" id="miniCards"></div>
            </div>
            <div class="panel details" id="details">センサー状態: 読み込み中...</div>
        </div>

        <script>
            const maxPoints = 30; // 画面に表示する最大の点数（1回の計測が約4〜5秒なので、約2〜3分ぶん）

            // 表示する値の一覧（key は /sensor の data の名前）
            // 単位も大きさも違うので、1つの値につき1つのグラフにする
            const SERIES = [
                { key: 'gas',         name: 'ガス抵抗値（320℃）', unit: 'Ω', color: '#3987e5', digits: 0 },
                { key: 'temperature', name: '温度',       unit: '℃',   color: '#d95926', digits: 2 },
                { key: 'humidity',    name: '湿度',       unit: '%RH', color: '#199e70', digits: 2 },
                { key: 'absolute_humidity', name: '絶対湿度（空気1 m³の水）', unit: 'g/m³', color: '#7c5cc4', digits: 2 },
                { key: 'pressure',    name: '気圧',       unit: 'hPa', color: '#c98500', digits: 2 }
            ];

            function formatValue(v, item) {
                if (v === null || v === undefined) return '—';
                return v.toLocaleString('ja-JP', { minimumFractionDigits: item.digits, maximumFractionDigits: item.digits });
            }

            // カードとグラフを作る
            for (const item of SERIES) {
                const card = document.createElement('div');
                card.className = 'card';
                card.innerHTML =
                    '<div class="card-title"><span class="swatch" style="background:' + item.color + '"></span>' + item.name + '</div>' +
                    '<div class="value"><span>—</span><span class="unit">' + item.unit + '</span></div>' +
                    '<div class="chart-box"><canvas></canvas></div>';
                document.getElementById('cards').appendChild(card);
                item.valueEl = card.querySelector('.value span');

                item.chart = new Chart(card.querySelector('canvas'), {
                    type: 'line',
                    data: {
                        labels: [],
                        datasets: [{
                            label: item.name,
                            data: [],
                            borderColor: item.color,
                            backgroundColor: item.color,
                            borderWidth: 2,
                            tension: 0.2,
                            pointRadius: 0,
                            pointHoverRadius: 4
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        animation: false,
                        interaction: { mode: 'index', intersect: false }, // グラフ上のどこにマウスを置いても値が出る
                        plugins: {
                            legend: { display: false },
                            tooltip: {
                                callbacks: { label: (c) => item.name + ': ' + formatValue(c.parsed.y, item) + ' ' + item.unit }
                            }
                        },
                        scales: {
                            x: {
                                grid: { color: '#334155' },
                                ticks: { color: '#94a3b8', maxTicksLimit: 5, maxRotation: 0 }
                            },
                            y: {
                                grid: { color: '#334155' },
                                ticks: { color: '#94a3b8' },
                                grace: '10%' // 上下に少し余白を作って見やすくする
                            }
                        }
                    }
                });
            }

            // ===== 【追加】ヒーター温度ごとのガス抵抗値 =====
            const HEATER_TEMPS = __HEATER_TEMPS__; // server.py の HEATER_TEMPS
            const AI_TEMP = __AI_TEMP__;           // AIの判定に使う温度
            const GAS = SERIES[0];                 // 色・桁数はガス抵抗値のカードと同じ

            // 抵抗値を短く書く（例: 523k、1.2M）
            function shortOhm(v) {
                if (v >= 1e6) return parseFloat((v / 1e6).toFixed(1)) + 'M';
                if (v >= 1e3) return Math.round(v / 1e3) + 'k';
                return String(Math.round(v));
            }

            // 最新の計測（横軸＝ヒーター温度）。温度によって抵抗値が何倍も違うので縦軸は対数
            const scanChart = new Chart(document.getElementById('scanChart'), {
                type: 'line',
                data: {
                    labels: HEATER_TEMPS.map(t => t + '℃'),
                    datasets: [{ label: 'ガス抵抗値', data: [], borderColor: GAS.color, backgroundColor: GAS.color, borderWidth: 2, pointRadius: 4, pointHoverRadius: 6 }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: false,
                    interaction: { mode: 'index', intersect: false },
                    plugins: {
                        legend: { display: false },
                        tooltip: { callbacks: { label: (c) => 'ガス抵抗値: ' + formatValue(c.parsed.y, GAS) + ' Ω' } }
                    },
                    scales: {
                        x: { grid: { color: '#334155' }, ticks: { color: '#94a3b8' } },
                        y: {
                            type: 'logarithmic',
                            grid: { color: '#334155' },
                            ticks: {
                                color: '#94a3b8',
                                // 目盛りが多いときは 1・2・5 で始まる値だけ数字を出す
                                callback: (v, i, ticks) => {
                                    const m = Math.round(v / Math.pow(10, Math.floor(Math.log10(v))));
                                    return (ticks.length <= 6 || [1, 2, 5].includes(m)) ? shortOhm(v) : '';
                                }
                            }
                        }
                    }
                }
            });

            // 温度ごとの小さなグラフ（時間変化）を作る
            const miniCards = HEATER_TEMPS.map(t => {
                const card = document.createElement('div');
                card.className = 'mini';
                card.innerHTML =
                    '<div class="mini-title">' + t + '℃' + (t === AI_TEMP ? '（AI判定に使用）' : '') + '</div>' +
                    '<div class="mini-value">—</div>' +
                    '<div class="mini-box"><canvas></canvas></div>';
                document.getElementById('miniCards').appendChild(card);
                const chart = new Chart(card.querySelector('canvas'), {
                    type: 'line',
                    data: { labels: [], datasets: [{ label: t + '℃', data: [], borderColor: GAS.color, backgroundColor: GAS.color, borderWidth: 2, tension: 0.2, pointRadius: 0, pointHoverRadius: 4 }] },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        animation: false,
                        interaction: { mode: 'index', intersect: false },
                        plugins: {
                            legend: { display: false },
                            tooltip: { callbacks: { label: (c) => t + '℃: ' + formatValue(c.parsed.y, GAS) + ' Ω' } }
                        },
                        scales: {
                            x: { display: false },
                            y: { grid: { color: '#334155' }, ticks: { color: '#94a3b8', maxTicksLimit: 5, callback: (v) => shortOhm(v) }, grace: '5%' }
                        }
                    }
                });
                return { valueEl: card.querySelector('.mini-value'), chart: chart };
            });

            // グラフに1点追加し、上限を超えたら古いデータを消してスクロールさせる
            function pushPoint(chart, label, value) {
                chart.data.labels.push(label);
                chart.data.datasets[0].data.push(value);
                if (chart.data.labels.length > maxPoints) {
                    chart.data.labels.shift();
                    chart.data.datasets[0].data.shift();
                }
                chart.update();
            }

            // グラフにしない値（センサーの状態）を表示する
            function showDetails(d, timeStr) {
                const st = d.sensor_status;
                const items = [
                    ['ヒーター安定 (heat_stable)', d.heat_stable ? 'はい' : 'いいえ'],
                    ['ガス値有効 (gas_valid)', (st & 0x20) ? 'はい' : 'いいえ'], // status の bit5
                    ['status', '0x' + st.toString(16).toUpperCase().padStart(2, '0')],
                    ['gas_index', d.gas_index],
                    ['meas_index', d.meas_index],
                    ['10段階の計測時間', d.scan_seconds + ' 秒'],
                    ['端末ID', d.device_id],
                    ['最終更新', timeStr]
                ];
                document.getElementById('details').innerHTML =
                    items.map(([k, v]) => '<span>' + k + ': <b>' + v + '</b></span>').join('');
            }

            let lastTimestamp = null;

            async function fetchData() {
                try {
                    // AIの判定（/measure）とセンサーの全ての値（/sensor）を同時に取得
                    const [measure, sensor] = await Promise.all([
                        fetch('/measure').then(res => res.json()),
                        fetch('/sensor').then(res => res.json())
                    ]);

                    document.getElementById('status').innerText = measure.success ? measure.data.status : '準備中';
                    document.getElementById('message').innerText = measure.data.message;

                    // 新しい計測値が来たときだけグラフに追加する（同じ値を2回描かない）
                    if (sensor.success && sensor.data.timestamp !== lastTimestamp) {
                        lastTimestamp = sensor.data.timestamp;

                        // 現在時刻をプロットのラベル（横軸）にする
                        const now = new Date();
                        const timeStr = now.getHours() + ':' + String(now.getMinutes()).padStart(2, '0') + ':' + String(now.getSeconds()).padStart(2, '0');

                        for (const item of SERIES) {
                            const v = sensor.data[item.key]; // ヒーター準備中のガス値は null（グラフが途切れる）
                            item.valueEl.innerText = formatValue(v, item);
                            pushPoint(item.chart, timeStr, v);
                        }

                        // 【追加】ヒーター温度ごとのガス抵抗値
                        const scan = sensor.data.heater_scan || [];
                        scanChart.data.datasets[0].data = scan.map(s => s.gas);
                        scanChart.update();
                        scan.forEach((s, i) => {
                            if (!miniCards[i]) return;
                            miniCards[i].valueEl.innerText = formatValue(s.gas, GAS) + ' Ω';
                            pushPoint(miniCards[i].chart, timeStr, s.gas);
                        });

                        showDetails(sensor.data, timeStr);
                    }
                } catch (e) {
                    document.getElementById('status').innerText = "通信エラー";
                    document.getElementById('message').innerText = "ラズパイサーバーと通信できません。";
                }
            }

            // ===== 【追加】実験（ポンプと記録） =====
            let recording = false;

            function showMsg(text) { document.getElementById('expMsg').innerText = text || ''; }

            function escapeHtml(s) {
                return String(s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
            }

            async function post(url, body) {
                try {
                    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
                    const j = await res.json();
                    showMsg(j.success ? '' : j.message);
                    return j;
                } catch (e) {
                    showMsg('ラズパイと通信できません。');
                    return { success: false };
                }
            }

            async function setPump(state) { await post('/pump/' + state); refreshExp(); }

            async function setPower() {
                const j = await post('/pump/power', { percent: Number(document.getElementById('pumpPower').value) });
                if (j.success) showMsg('ポンプの強さを ' + j.power + '% にしました（保存しました）');
                refreshExp();
            }

            async function toggleRecord() {
                if (recording) {
                    const j = await post('/record/stop');
                    if (j.success) showMsg('保存しました：' + j.file);
                } else {
                    await post('/record/start', { label: document.getElementById('label').value });
                }
                await refreshExp();
                refreshFiles();
            }

            async function mark(ev) {
                const j = await post('/record/mark', { event: ev });
                if (j.success) showMsg('目印「' + j.event + '」を記録しました');
            }

            async function refreshExp() {
                try {
                    const s = await (await fetch('/record/status')).json();
                    recording = s.recording;
                    const ps = document.getElementById('pumpState');
                    ps.innerText = s.pump ? 'ON（' + s.pump_power + '% で回っています）' : 'OFF';
                    ps.className = s.pump ? 'state-on' : 'state-off';
                    const pp = document.getElementById('pumpPower');
                    if (document.activeElement !== pp) pp.value = s.pump_power;  // 入力中は書きかえない
                    const rs = document.getElementById('recState');
                    rs.innerText = s.recording ? ('記録中：' + s.label + '（' + s.elapsed_s + '秒・' + s.rows + '行）') : '記録していません';
                    rs.className = s.recording ? 'rec-on' : 'state-off';
                    const btn = document.getElementById('recBtn');
                    btn.innerText = s.recording ? '記録終了' : '記録開始';
                    btn.className = s.recording ? 'btn stop' : 'btn primary';
                    document.getElementById('label').disabled = s.recording;
                } catch (e) {}
            }

            async function refreshFiles() {
                const el = document.getElementById('files');
                try {
                    const j = await (await fetch('/record/files')).json();
                    if (!j.success) { el.innerText = j.message; return; }
                    el.innerHTML = j.files.length ? j.files.slice(0, 10).map(f =>
                        '<a href="/record/files/' + encodeURIComponent(f.name) + '">' + escapeHtml(f.name) + '</a>').join('<br>') : 'まだありません';
                } catch (e) { el.innerText = '—'; }
            }

            // 【追加】吸い取り式の測定（2-7）。1秒ごとに段階・残り秒数・案内を出す
            const PHASE_NAMES = { starting: '準備', prepare: '換気', baseline: '基準', sample: 'くわえる',
                                  recover: '換気（離したあと）', analyzing: '計算' };
            let measRunning = false;

            async function startMeasure(short) {
                const j = await post('/measure/start', { label: document.getElementById('label').value, short: short });
                if (j.success) showMsg(short ? '流れだけ試します（短い版。結果は参考になりません）' : '測定を始めました');
                refreshMeasure(); refreshExp();
            }

            async function cancelMeasure() { await post('/measure/cancel'); refreshMeasure(); refreshExp(); }

            function fmt(v, digits, unit) { return v === null || v === undefined ? '—' : v.toFixed(digits) + (unit || ''); }

            async function refreshMeasure() {
                try {
                    const s = (await (await fetch('/measure/status')).json()).data;
                    document.getElementById('measGuide').innerText = s.running ? (s.guide || '準備しています') : (s.message || '—');
                    document.getElementById('measPhase').innerText = s.running
                        ? (s.phase_index + '/' + s.phase_count + '：' + (PHASE_NAMES[s.phase] || s.phase)
                           + (s.remaining_s !== null ? '　あと ' + Math.ceil(s.remaining_s) + ' 秒' : '') + '（' + s.label + '）')
                        : '';
                    document.getElementById('measBar').style.width = (s.running && s.total_s ? Math.min(100, 100 * s.elapsed_s / s.total_s) : 0) + '%';
                    document.getElementById('measBtn').disabled = s.running;
                    document.getElementById('measShortBtn').disabled = s.running;
                    const r = s.result;
                    document.getElementById('measResult').innerText = r
                        ? '前回の結果（' + s.label + (s.short ? '・短い版' : '') + '）：320℃ の比 ' + fmt(r.ratio_320, 2)
                          + '（1 より小さいほど反応が大きい）・絶対湿度の上がり ' + fmt(r.ah_rise, 1, ' g/m³')
                          + '・戻るまで ' + fmt(r.recover_s, 0, ' 秒') + '・データ 基準 ' + r.n_base + ' 回＋くわえた間 ' + r.n_sample + ' 回'
                          + (r.quality !== 'ok' ? '（少ないので参考）' : '')
                        : '';
                    if (measRunning && !s.running) { refreshExp(); refreshFiles(); }
                    measRunning = s.running;
                } catch (e) {}
            }

            setInterval(refreshMeasure, 1000);
            refreshMeasure();

            // 【追加】電池残量（PiSugar 3）。20% 以下は赤で出す
            async function refreshBattery() {
                const el = document.getElementById('battery');
                try {
                    const b = (await (await fetch('/battery')).json()).data;
                    if (!b.available) { el.innerText = '電池：' + b.message; el.className = 'message'; return; }
                    el.innerText = '電池：' + b.percent + '%（' + b.voltage.toFixed(2) + ' V' + (b.plugged ? '・充電器につながっています' : '') + '）';
                    el.className = b.percent <= 20 ? 'rec-on' : 'message';
                } catch (e) { el.innerText = '電池：—'; el.className = 'message'; }
            }

            // 【追加】CPU の温度と、電池が減ったときの自動停止。温度が高い・電圧が下がった・電池が少ないときは赤で出す
            async function refreshSystem() {
                const el = document.getElementById('system');
                try {
                    const s = (await (await fetch('/system')).json()).data;
                    const parts = ['CPU：' + (s.cpu_temp === null ? '—' : s.cpu_temp.toFixed(1) + '℃')];
                    parts.push(...s.throttled_text);
                    parts.push('自動停止：' + (s.can_shutdown ? '設定済み' : s.can_shutdown === false ? '未設定（Pi で1回だけ設定が必要）' : '確認中'));
                    parts.push('電源ボタン：' + (s.soft_shutdown ? '長押しで安全に終了' : s.soft_shutdown === false ? '長押しですぐ切れる' + (s.button_message ? '（' + s.button_message + '）' : '') : '確認中'));
                    if (s.low_battery_count > 0 && !s.shutdown)
                        parts.push((s.low_battery_test ? '【試験】' : '') + '電池が少なくなっています（' + s.low_battery_count + '/' + s.low_battery_count_limit + ' 回目。続くと電源を切ります）');
                    if (s.shutdown) parts.push(s.shutdown);
                    el.innerText = parts.join('・');
                    const bad = (s.cpu_temp !== null && s.cpu_temp >= s.cpu_temp_warn) || (s.throttled & 0x5) || s.low_battery_count > 0 || s.shutdown;
                    el.className = bad ? 'rec-on' : 'message';
                } catch (e) { el.innerText = 'CPU：—'; el.className = 'message'; }
            }

            setInterval(refreshBattery, 10000);
            refreshBattery();
            setInterval(refreshSystem, 10000);
            refreshSystem();
            setInterval(refreshExp, 2000);
            refreshExp();
            refreshFiles();

            // 2秒ごとに実行
            setInterval(fetchData, 2000);
            fetchData(); // 初回実行
        </script>
    </body>
    </html>
    """.replace("__HEATER_TEMPS__", str(HEATER_TEMPS)).replace("__AI_TEMP__", str(HEATER_TEMPS[AI_PROFILE])) \
       .replace("__SOFT_START__", f"{PUMP_SOFT_START_S:g}")

# =========================================================
# メイン処理
# =========================================================
if __name__ == '__main__':
    # バックグラウンドで自動計測スレッドをスタートさせる
    measurement_thread = threading.Thread(target=sensor_loop, daemon=True)
    measurement_thread.start()
    threading.Thread(target=battery_loop, daemon=True).start()  # 【追加】電池残量を定期的に読む
    threading.Thread(target=button_loop, daemon=True).start()   # 【追加】電源ボタンの長押しで安全に止める（2-6）
    signal.signal(signal.SIGTERM, on_sigterm)                   # 【追加】終わるときに PiSugar の設定を戻す（2-6）

    print("AIサーバーを起動します。ポート8080で待機中...")
    app.run(host='0.0.0.0', port=8080)