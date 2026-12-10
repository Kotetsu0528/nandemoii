import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("データの読み込みと学習を開始します...")

# 1. CSVデータの読み込み
df = pd.read_csv("sensor_data.csv")

# 2. 特徴量（入力するセンサー値）とラベル（正解のにおい）に分ける
X = df[["Temperature", "Humidity", "Gas"]]
y = df["Label"]

# 3. データを学習用(8割)とテスト用(2割)に分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. AIモデルの作成と学習（ランダムフォレストを使用）
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. 精度の確認（テストデータで答え合わせ）
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"学習完了！ AIの正解率は {accuracy * 100:.1f} % です。")

# 6. 学習したモデルをファイルとして保存
joblib.dump(model, "smell_model.pkl")
print("モデルを 'smell_model.pkl' として保存しました。")
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("データの読み込みと『高度な特徴量化』を開始します...")

# 1. CSVデータの読み込み
df = pd.read_csv("sensor_data.csv")

# =========================================================
# 【強化】特徴量エンジニアリング（AIに渡すヒントを増やす）
# =========================================================

# ① 温湿度補正（温度と湿度から、ベースのガス値のズレを簡易計算して補正する）
# ※湿度が上がるとガス抵抗値が下がる物理特性を数式で和らげます
df['Hum_Comp_Gas'] = df['Gas'] * (1 + 0.02 * (df['Humidity'] - 60))

# ② ガス値の変化率（1つ前のデータから何倍になったか）
# ラベルごとにデータが切り替わるため、同じラベル内での変化を取る
df['Gas_Rate'] = df.groupby('Label')['Gas'].pct_change().fillna(0)

# ③ 5データ分（約10秒間）の移動平均（ノイズ除去）
df['Gas_RollMean'] = df.groupby('Label')['Gas'].transform(lambda x: x.rolling(5, min_periods=1).mean())
# 【データ洗練】foodsmell の中から、normalと被っているゴミデータと異常値をカット
# 45,000Ω以下（しっかりにおいを検知して数値が落ちた瞬間だけ）を本物のデータとする
df = df[~((df['Label'] == 'foodsmell_breath') & (df['Gas'] > 45000))]

# あまりにも高すぎる10万Ω以上の異常なfoodsmellデータもカット
df = df[~((df['Label'] == 'foodsmell_breath') & (df['Gas'] > 100000))]

# AIに学習させる「新しい特徴量」のリスト
feature_cols = ["Temperature", "Humidity", "Gas", "Hum_Comp_Gas", "Gas_Rate", "Gas_RollMean"]

X = df[feature_cols]
y = df["Label"]

# 3. データを学習用(8割)とテスト用(2割)に分割
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. AIモデルの作成と学習（パラメータを調整して過学習を防ぐ）
# n_estimators=200（木の数を増やして安定化）, max_depth=10（深くしすぎず一般化）
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# 5. 精度の確認
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"学習完了！ 拡張AIの正解率は {accuracy * 100:.1f} % です。")

# 6. モデルを保存
joblib.dump(model, "smell_model.pkl")
print("洗練されたAIモデルを 'smell_model.pkl' として保存しました。")
"""
