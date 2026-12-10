import time
import joblib
import pandas as pd
import bme680

# 1. 学習済みAIモデルの読み込み
try:
    model = joblib.load("smell_model.pkl")
    print("AIモデルを読み込みました！判定を開始します。")
except FileNotFoundError:
    print("エラー: smell_model.pkl が見つかりません。先に2_train_model.pyを実行してください。")
    exit()

# 2. センサーの初期設定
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

# 3. リアルタイム判定ループ
print("判定中... センサーに息を吹きかけてみてください。(Ctrl+Cで終了)")
try:
    while True:
        if sensor.get_sensor_data() and sensor.data.heat_stable:
            temp = sensor.data.temperature
            hum = sensor.data.humidity
            gas = sensor.data.gas_resistance
            
            # センサー値をAIに入力する形に変換
            input_data = pd.DataFrame([[temp, hum, gas]], columns=["Temperature", "Humidity", "Gas"])
            
            # 推論（判定）の実行
            prediction = model.predict(input_data)
            detected_smell = prediction[0]
            
            print(f"現在のにおい: 【 {detected_smell} 】 (温:{temp:.1f}℃ 湿:{hum:.1f}% ガス:{gas:.1f}Ω)")
        
        time.sleep(2)

except KeyboardInterrupt:
    print("\n判定を終了します。")
