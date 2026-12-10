"""
import time
import csv
import bme680

# =========================================================
# 【設定】計測するにおいの種類（ラベル）
# 計測を行う前に、取得したいにおいのコメントアウト(#)を外して1つだけ有効にしてください
# =========================================================
#SMELL_LABEL = "normal_breath"           # 平常時の息
SMELL_LABEL = "foodsmell_breath"	  # においのきつい食べ物を食べた時のにおい
#SMELL_LABEL = "alcohol_breath"          # お酒のにおい
#SMELL_LABEL = "tobacco_breath"          # ヤニ（タバコ）のにおい

CSV_FILENAME = "sensor_data.csv"

# =========================================================
# センサーの初期設定
# =========================================================
try:
    # I2Cアドレスのデフォルト(0x76)で接続を試みる
    sensor = bme680.BME680(bme680.I2C_ADDR_PRIMARY)
except (RuntimeError, IOError):
    # 失敗した場合はもう一つのアドレス(0x77)で接続を試みる
    sensor = bme680.BME680(bme680.I2C_ADDR_SECONDARY)

# センサーの精度設定（公式の推奨値）
sensor.set_humidity_oversample(bme680.OS_2X)
sensor.set_pressure_oversample(bme680.OS_4X)
sensor.set_temperature_oversample(bme680.OS_8X)
sensor.set_filter(bme680.FILTER_SIZE_3)

# ガス計測（におい検知）を有効化し、ヒーターの温度と時間を設定
sensor.set_gas_status(bme680.ENABLE_GAS_MEAS)
sensor.set_gas_heater_temperature(320)
sensor.set_gas_heater_duration(150)
sensor.select_gas_heater_profile(0)

# =========================================================
# メインの計測・保存ループ
# =========================================================
print(f"「{SMELL_LABEL}」のデータ収集を開始します。Ctrl+Cで終了します。")
print("※ガスセンサーのヒーターが安定するまで最初の数秒は準備中になります。")

with open(CSV_FILENAME, mode='a', newline='') as file:
    writer = csv.writer(file)
    
    # ファイルが空の場合のみ1行目にヘッダーを書き込む
    if file.tell() == 0:
        writer.writerow(["Temperature", "Humidity", "Gas", "Label"])

    try:
        while True:
            # センサーからのデータ取得に成功した場合
            if sensor.get_sensor_data():
                temp = sensor.data.temperature
                hum = sensor.data.humidity
                
                # ガスセンサーのヒーターが安定しているか確認
                if sensor.data.heat_stable:
                    gas = sensor.data.gas_resistance
                    
                    # CSVに書き込み
                    writer.writerow([temp, hum, gas, SMELL_LABEL])
                    print(f"記録中... 温度:{temp:.1f}℃ 湿度:{hum:.1f}% ガス:{gas:.1f}Ω ラベル:{SMELL_LABEL}")
                else:
                    # 温度や湿度は取れているが、ガスセンサーがまだ温まっていない時
                    print("センサーが準備中、または読み取りエラーです。")
            else:
                print("センサーが準備中、または読み取りエラーです。")

            # 2秒待って次の計測へ
            time.sleep(2) 

    except KeyboardInterrupt:
        print("\nデータ収集を無事に終了しました。")
"""
import time
import os
import csv
import bme680
from datetime import datetime # タイムスタンプ用に取得

CSV_FILE = "sensor_data.csv"
# サンプリング間隔（秒）を定数化しておくと後で調整しやすいです
SAMPLING_INTERVAL = 2.0 

# --- CSVファイルの初期化処理 ---
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        # Timestamp と Pressure を追加
        writer.writerow(["Timestamp", "Temperature", "Humidity", "Pressure", "Gas", "Label"])
    print(f"新規に {CSV_FILE} を作成しました。")

# --- BME688 センサーの初期化 ---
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

# --- 収集メニューの定義 ---
LABEL_MENU = {
    "0": ("clean_air", "部屋のクリーンな空気（背景データ）"),
    "1": ("normal_breath", "においのない綺麗な息"),
    "2": ("alcohol_breath", "アルコールのにおい"),
    "3": ("tabacco_breath", "タバコのにおい"),
    "4": ("foodsmell_breath", "食べ物のにおい"),
}

def collect_data():
    print("========================================")
    print("  👃 対話型 においデータ収集ツール  ")
    print("  ※注意: 起動後20〜30分は値が変動しやすいです")
    print("========================================")

    try:
        while True:
            print("\n【計測するラベルを選んでください】")
            for key, (label, desc) in LABEL_MENU.items():
                print(f"  [{key}] {label} ({desc})")
            print("  [9] 終了する")
            
            choice = input("\n番号を入力してください > ").strip()
            
            if choice == "9":
                print("データ収集を終了します。お疲れ様でした！")
                break
            
            if choice not in LABEL_MENU:
                print("⚠️ 無効な番号です。もう一度入力してください。")
                continue
                
            target_label, label_desc = LABEL_MENU[choice]
            
            try:
                duration_sec = int(input(f"「{label_desc}」の計測時間を何秒にしますか？（例: 30） > "))
            except ValueError:
                print("⚠️ 数値を入力してください。")
                continue

            print(f"\n🚀 「{label_desc}」 の計測を開始します（{duration_sec}秒間）")
            print("準備をしてお待ちください...")
            time.sleep(2) 

            start_time = time.time()
            saved_count = 0

            with open(CSV_FILE, mode='a', newline='') as f:
                writer = csv.writer(f)
                
                while time.time() - start_time < duration_sec:
                    if sensor.get_sensor_data() and sensor.data.heat_stable:
                        # タイムスタンプと気圧を取得
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        temp = float(sensor.data.temperature)
                        hum = float(sensor.data.humidity)
                        pres = float(sensor.data.pressure) # 気圧追加
                        gas = float(sensor.data.gas_resistance)

                        # CSVへ書き込み (フォーマットを更新)
                        writer.writerow([timestamp, temp, hum, pres, gas, target_label])
                        f.flush() 
                        
                        saved_count += 1
                        remaining = int(duration_sec - (time.time() - start_time))
                        print(f"[{saved_count}件目] 温:{temp:.1f}℃ 湿:{hum:.1f}% 圧:{pres:.1f}hPa ガス:{gas:.0f}Ω | 残 {remaining}秒")
                    
                    time.sleep(SAMPLING_INTERVAL)

            print(f"\n✅ 「{label_desc}」 のデータを {saved_count} 件保存しました！")
            print("--------------------------------------------------")
            print("💡 次の計測に移る前に、必要に応じて【換気タイム】を挟んでください。")
            print("--------------------------------------------------")

    except KeyboardInterrupt:
        # Ctrl+C が押された時の処理
        print("\n\n🛑 計測が中断されました。プログラムを安全に終了します。")

if __name__ == "__main__":
    collect_data()
