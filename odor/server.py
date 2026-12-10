# -*- coding: utf-8 -*-
"""
においセンサー サーバー（Flask・ポート8080）

起動:  python3 server.py   （常時起動は odor-sensor.service を使う）

API
  POST/GET /session/start   測定を1回始める（約1分）。実行中なら 409
  GET      /session/status  今の段階・残り秒数・結果
  GET      /measure         従来と同じ形のJSON（最後の測定結果。測定中は success=false）
  GET      /plot            確認用の画面（グラフ＋測定開始ボタン）
  GET      /api/live        画面用の最近の値
  POST     /model/reload    学習し直したモデルを読み込み直す
"""
import time

from flask import Flask, jsonify, request

from odor_core import LABELS_JA, Station, load_config

cfg = load_config()
station = Station(cfg).start()
app = Flask(__name__)

# アプリに返す status 名（チームのフロントエンドと合わせる）
STATUS_NAME = {"normal": "normal_breath", "alcohol": "alcohol_breath", "tobacco": "tobacco_breath",
               "garlic": "garlic_breath", "coffee": "coffee_breath"}

# 表示メッセージ。未成年も使うため、原因を決めつけない言い方にしている
ADVICE = {
    "normal": "強いにおいは検知されませんでした。この調子です！",
    "alcohol": "アルコール系のにおいを検知しました。マウスウォッシュや除菌剤でも反応することがあります。水を飲む・うがいがおすすめです。",
    "tobacco": "たばこ系のにおいを検知しました。周りのにおいが移っている場合もあります。歯みがきやガムがおすすめです。",
    "garlic": "にんにく系のにおいを検知しました。歯みがき・舌みがきや、牛乳・りんごでやわらぐことがあります。",
    "coffee": "コーヒーのにおいを検知しました。水を飲む・うがいでやわらぎます。",
    "uncertain": "はっきり判定できませんでした。もう一度お試しください。",
    "no_breath": "息が検出できませんでした。じょうごの2〜3cm手前から、合図に合わせて4秒吹いてください。",
    "unstable_baseline": "センサーが安定していませんでした。少し待ってから、もう一度お試しください。",
    "sensor_error": "センサーの読み取りに失敗しました。少し待ってから、もう一度お試しください。",
    "no_model": "測定はできましたが、判定用のモデルがまだありません。",
}
PHASE_MSG = {"purge": "換気しています", "baseline": "基準を測っています。少しお待ちください",
             "blow": "今です！じょうごの2〜3cm手前から吹いてください", "hold": "測定しています",
             "recover": "片付け中（換気しています）", "analyzing": "判定しています", "idle": "待機中"}


@app.after_request
def cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


def result_view(r):
    """結果を、表示用の status と message に変換する"""
    if r is None:
        return None
    q = r["quality"]
    if q != "ok":
        key = q
    elif r["label"] is None:
        key = "no_model"
    elif r["confidence"] is not None and r["confidence"] < cfg["min_confidence"]:
        key = "uncertain"
    else:
        key = r["label"]
    return {"key": key, "status": STATUS_NAME.get(key, key), "message": ADVICE.get(key, key),
            "label_ja": LABELS_JA.get(key, ""), "confidence": r["confidence"],
            "session_id": r["session_id"], "finished": int(r["finished"])}


def latest_raw_ohms():
    mid = len(cfg["heater_profiles"]) // 2
    with station.lock:
        for rec in reversed(station.live):
            if rec["idx"] == mid and rec["gas"]:
                return float(rec["gas"])
    return 0.0


@app.route("/session/start", methods=["POST", "GET"])
def session_start():
    meta = {}
    body = request.get_json(silent=True) or {}
    for k in ("participant", "note"):
        v = body.get(k) or request.args.get(k)
        if v:
            meta[k] = str(v)[:40]
    meta.setdefault("participant", "LIVE")
    meta["label"] = ""          # 本番の測定はラベルなし（予測結果だけ記録）
    try:
        sid = station.start_session(meta)
    except RuntimeError:
        return jsonify({"success": False, "message": "測定中です。終わるまでお待ちください。"}), 409
    total = sum(p[1] for p in cfg["phases"]) * cfg["time_scale"]
    return jsonify({"success": True, "session_id": sid, "expected_seconds": round(total)})


@app.route("/session/status")
def session_status():
    st = station.status()
    st["message"] = PHASE_MSG.get(st["phase"], st["phase"])
    st["prompt_blow"] = st["phase"] == "blow"
    st["result"] = result_view(station.last_result)
    return jsonify(st)


@app.route("/measure")
def measure():
    st = station.status()
    now = int(time.time())
    if st["busy"]:
        return jsonify({"success": False, "data": {"rawOhms": latest_raw_ohms(), "score": 0,
                        "status": "measuring", "message": PHASE_MSG.get(st["phase"], ""),
                        "timestamp": now}})
    v = result_view(station.last_result)
    if v is None:
        msg = "センサーを温めています" if st["warming_up"] else "測定を開始してください"
        return jsonify({"success": False, "data": {"rawOhms": latest_raw_ohms(), "score": 0,
                        "status": "準備中", "message": msg, "timestamp": now}})
    score = int(round((v["confidence"] or 0) * 100))
    return jsonify({"success": True, "data": {"rawOhms": latest_raw_ohms(), "score": score,
                    "status": v["status"], "message": v["message"], "timestamp": v["finished"],
                    "session_id": v["session_id"]}})


@app.route("/api/live")
def api_live():
    since = float(request.args.get("since", 0))
    with station.lock:
        pts = [{"ts": round(r["ts"], 2), "temp": r["temp"], "gas": r["gas"], "rh": round(r["RH"], 1),
                "phase": r["phase"]} for r in station.live if r["ts"] > since]
    return jsonify({"points": pts[-400:], "now": time.time()})


@app.route("/model/reload", methods=["POST"])
def model_reload():
    ok = station.load_model()
    return jsonify({"success": ok, "model": (station.model or {}).get("model_name")})


PLOT_HTML = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>においセンサー</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px}
.wrap{max-width:860px;margin:0 auto;display:grid;gap:12px}
.card{background:#1e293b;border-radius:10px;padding:16px}
#phase{font-size:1.5rem;font-weight:700}
#phase.blow{color:#fbbf24}
#res{font-size:1.1rem;line-height:1.6}
button{font-size:1.1rem;padding:10px 20px;border-radius:8px;border:0;background:#38bdf8;color:#0f172a;font-weight:700}
button:disabled{background:#475569;color:#94a3b8}
.muted{color:#94a3b8;font-size:.9rem}
.chart{height:320px}
</style></head><body><div class="wrap">
<div class="card"><div id="phase">接続中…</div><div class="muted" id="left"></div>
<p><button id="go">測定を開始する（約1分）</button></p></div>
<div class="card"><div id="res" class="muted">まだ測定していません</div></div>
<div class="card chart"><canvas id="c"></canvas></div>
<div class="muted">グラフはヒーター温度ごとのガス抵抗値（対数）。息が入ると下がります。</div>
</div><script>
const temps=__TEMPS__, colors=['#38bdf8','#a3e635','#fbbf24','#f472b6','#c084fc'];
const ch=new Chart(document.getElementById('c'),{type:'line',data:{datasets:temps.map((t,i)=>({label:t+'℃',data:[],borderColor:colors[i%5],pointRadius:0,borderWidth:2}))},
 options:{animation:false,maintainAspectRatio:false,scales:{x:{type:'linear',ticks:{color:'#94a3b8'},title:{display:true,text:'秒',color:'#94a3b8'}},
 y:{type:'logarithmic',ticks:{color:'#94a3b8'}}},plugins:{legend:{labels:{color:'#e2e8f0'}}}}});
let since=0,t0=null;
async function live(){try{const j=await (await fetch('/api/live?since='+since)).json();
 for(const p of j.points){if(t0===null)t0=p.ts;const i=temps.indexOf(p.temp);if(i>=0&&p.gas)ch.data.datasets[i].data.push({x:p.ts-t0,y:p.gas});since=p.ts;}
 const cut=(j.now-(t0||j.now))-120;ch.data.datasets.forEach(d=>{while(d.data.length&&d.data[0].x<cut)d.data.shift();});ch.update();}catch(e){}}
async function status(){try{const s=await (await fetch('/session/status')).json();
 const ph=document.getElementById('phase');ph.textContent=s.message+(s.warming_up?'（センサー予熱中）':'');ph.className=s.phase;
 document.getElementById('left').textContent=s.busy?('残り '+s.seconds_left+' 秒（この段階）'):'';
 document.getElementById('go').disabled=s.busy;
 if(s.result){const r=s.result;document.getElementById('res').innerHTML='<b>'+(r.label_ja||r.status)+'</b>'+(r.confidence!=null?'　確信度 '+Math.round(r.confidence*100)+'%':'')+'<br>'+r.message;}
}catch(e){document.getElementById('phase').textContent='サーバーに接続できません';}}
document.getElementById('go').onclick=async()=>{await fetch('/session/start',{method:'POST'});status();};
setInterval(live,1000);setInterval(status,500);live();status();
</script></body></html>"""


@app.route("/")
@app.route("/plot")
def plot():
    temps = [int(t) for t, _ in cfg["heater_profiles"]]
    return PLOT_HTML.replace("__TEMPS__", str(temps))


if __name__ == "__main__":
    print("においセンサー サーバーを起動します（ポート8080）")
    try:
        app.run(host="0.0.0.0", port=8080, threaded=True)
    finally:
        station.stop()
