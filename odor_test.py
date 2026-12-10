import bme680
import time

try:
    # センサーに接続します（BME688もこの方法で自動で見つかります）
    sensor = bme680.BME680(bme680.I2C_ADDR_PRIMARY)
except IOError:
    sensor = bme680.BME680(bme680.I2C_ADDR_SECONDARY)

# においを嗅ぐための内蔵ヒーターを温める設定です
sensor.set_gas_heater_temperature(320) # 320度まで熱します
sensor.set_gas_heater_duration(150)    # 150ミリ秒間だけ熱をキープします
sensor.select_gas_heater_profile(0)

print("においセンサーの測定を開始します！止める時は Ctrl と C を同時に押してください。")

try:
    while True:
        # センサーから最新のデータを取得できたら画面に出します
        if sensor.get_sensor_data():
            if sensor.data.heat_stable:
                # この gas_resistance というのが「においの強さ」を表す数値です
                print(f"におい数値（抵抗値）: {sensor.data.gas_resistance} Ohms")
            else:
                print("センサーを温めています（準備中）...")
        time.sleep(1) # 1秒ごとにこの作業を繰り返します
except KeyboardInterrupt:
    print("\n測定を終了しました。")
