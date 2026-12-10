# においセンサー 測定プログラム v2

1回の測定（約1分）を「換気 → 基準値 → 吹く → 閉じ込め → 戻し」の順に自動で進め、
ヒーター温度を4段階で切り替えながら BME688 の反応を記録し、特徴量を計算して判定します。

## ファイル

| ファイル | 役割 |
|---|---|
| `odor_core.py` | 共通部分（センサー・ファン・測定の進行・特徴量・品質判定・保存） |
| `collect.py` | データ収集ツール（対話式） |
| `train.py` | 学習ツール（人単位で評価してモデルを保存） |
| `server.py` | 本番用サーバー（ポート8080。アプリから使うAPIと確認用画面） |
| `fan_test.py` | ファンの動作確認 |
| `config.example.json` | 設定の例（`config.json` にコピーして使う） |
| `odor-sensor.service` | 電源ONで server.py を自動起動する設定 |
| `odor-ngrok.service` | 電源ONで ngrok を自動起動する設定（任意） |

旧ファイル（ホームの `server.py`、`sensor_data.csv`、`smell_model.pkl`）は使いません。
新しいプログラムは `~/odor/` に置き、旧ファイルと混ざらないようにします。

## 1. ラズパイに入れる

zip をラズパイのホームに送り（Termius の SFTP、または PC から `scp odor_v2.zip pai@<IP>:~`）、

```bash
cd ~ && unzip odor_v2.zip -d odor && cd odor
source ~/sensor_env/bin/activate
pip install flask pandas scikit-learn joblib bme680 gpiozero
```

旧サーバーが動いていたら止めます（同じ 8080 番を使うため）。

## 2. 動作確認

```bash
python3 fan_test.py                                   # ファンが3秒ずつ回る／止まる
ODOR_FAKE=1 ODOR_TIME_SCALE=0.2 python3 server.py     # ハードなしで画面と流れを確認（疑似センサー）
```

ブラウザで `http://<ラズパイのIP>:8080/plot` を開くと、グラフと「測定を開始する」ボタンが出ます。

## 3. データを集める（collect.py）

```bash
sudo systemctl stop odor-sensor   # サービスを入れた後は、収集の前に止める
python3 collect.py
```

- **参加者IDは番号（P01 など）だけ**。名前との対応表は紙などで別に管理します。
- ラベル：普通の息／酒／たばこ／にんにく／コーヒー／吹かない／見本（人以外）
- **酒・たばこは成人の協力者だけ**。プログラムが成人確認をし、「いいえ」なら記録しません。
  データのために飲酒・喫煙をしてもらうことはしません。
- 電源を入れてから約20分はセンサーが安定しないため、その間の測定は学習に使われません。

おすすめの順番：

1. **見本で確認**（ラベル7）：コーヒーやにんにくの見本をじょうごの前にかざし、反応が出るかを見る
2. **予備収集**（チーム数人）：普通の息・コーヒー・にんにくを数回ずつ
3. **本番収集**（最終ケースで）：1ラベルにつき **8人以上・合計30回以上** が目安

保存先：`data/features.csv`（1回=1行）、`data/sessions/<ID>.csv`（生データ）

## 4. 学習する（train.py）

```bash
python3 train.py
```

- 品質が ok の測定だけを使います。
- **人単位**で分けて評価します（学習に使っていない人で当たるか）。
- ランダムフォレストとロジスティック回帰を比べ、良い方を `models/odor_model.pkl` に保存します。
- 評価の詳細は `models/train_report.txt`。

## 5. サーバーを動かす

```bash
sudo cp odor-sensor.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now odor-sensor
journalctl -u odor-sensor -f        # ログを見る
```

`odor-sensor.service` の中の `User`・パス（`/home/pai/odor`、`/home/pai/sensor_env`）は環境に合わせてください。
ngrok も自動起動するなら、`odor-ngrok.service` の ngrok の場所とドメインを書き換えて同じように登録します。

## 6. アプリ（チーム）向けの API

| API | 中身 |
|---|---|
| `POST /session/start` | 測定を開始（約1分）。測定中なら 409 |
| `GET /session/status` | `phase`（purge/baseline/blow/hold/recover/analyzing/idle）、`seconds_left`、`prompt_blow`（true の間だけ「吹いて」と表示）、`result` |
| `GET /measure` | 従来と同じ形：`{"success", "data": {"rawOhms","score","status","message","timestamp"}}` |

**以前からの変更点**

- 測定は `/session/start` で始めます（以前のように2秒ごとに勝手に判定はしません）
- `status` の値：`normal_breath` / `alcohol_breath` / `tobacco_breath` / `garlic_breath` / `coffee_breath`
  と、`uncertain`（判定できない）/ `no_breath`（息が入っていない）/ `unstable_baseline` / `sensor_error` /
  `no_model` / `measuring`（測定中）/ `準備中`
- `foodsmell_breath` は `garlic_breath` と `coffee_breath` に分かれました。以前の `tabacco_breath` は `tobacco_breath` に直しました
- `score` は判定の確信度（0〜100）

## 7. あとで調整する設定（config.json）

`config.example.json` を `config.json` にコピーして書き換えます。

| 項目 | 意味 | 調整の目安 |
|---|---|---|
| `phases` | 各段階の秒数 | 見本の確認で、反応がいちばん下がる時刻（`t_min_*`）が hold の途中に来るように |
| `min_delta_rh` | 息が入ったと判断する湿度の上昇 | 普通に吹いたときの `d_rh` の半分くらい |
| `max_baseline_cv` | 基準値のばらつきの上限 | 換気が足りず `unstable_baseline` が多いなら purge を延ばす |
| `min_confidence` | これ未満は「判定できない」 | 0.5〜0.7 |

ヒーター温度（`heater_profiles`）を変えると特徴量の列が変わるため、それまでのデータとは別のCSVに保存されます。
