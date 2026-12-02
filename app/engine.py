import os, json, time, uuid, sqlite3, datetime
from pathlib import Path
import numpy as np, torch, matplotlib
from PIL import Image
from torchvision import models, transforms

HOME = os.environ.get("INSPECTAI_HOME", "/kaggle/working")
CFG = json.load(open(f"{HOME}/weights/router_config.json"))
LINES = CFG["lines"]
STEEL_MIN_CONF = CFG.get("steel_min_confidence", 0.90)
PRODUCTS = list(LINES) + ["steel"]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
STEEL_W = {"crazing": 0.5, "inclusion": 0.7, "patches": 0.6,
           "pitted_surface": 0.8, "rolled-in_scale": 0.6, "scratches": 0.5}
DB = f"{HOME}/outputs/inspectai.db"
HEAT_DIR = f"{HOME}/outputs/heatmaps"
os.makedirs(HEAT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

_pc, _steel = {}, {}
_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def _patchcore(product):
    if product not in _pc:
        from anomalib.models import Patchcore
        from anomalib.engine import Engine
        _pc[product] = dict(model=Patchcore(), engine=Engine(enable_progress_bar=False), loaded=False)
    return _pc[product]

def anomaly_score(path, product):
    m = _patchcore(product)
    kw = {} if m["loaded"] else dict(ckpt_path=f"{HOME}/weights/{LINES[product]['model']}")
    b = m["engine"].predict(model=m["model"], data_path=str(path), **kw)[0]
    m["loaded"] = True
    return float(b.pred_score.flatten()[0]), b.anomaly_map[0].detach().cpu().numpy()

def _steel_model():
    if "m" not in _steel:
        m = models.resnet18(weights=None)
        m.fc = torch.nn.Linear(512, len(CLASSES))
        m.load_state_dict(torch.load(f"{HOME}/weights/neu_resnet18_best.pt", map_location=device))
        _steel["m"] = m.to(device).eval()
    return _steel["m"]

@torch.no_grad()
def classify_steel(path):
    x = _tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    p = torch.softmax(_steel_model()(x), dim=1)[0].cpu().numpy()
    k = int(p.argmax()); return CLASSES[k], float(p[k])

def save_heatmap(path, amap, name):
    img = np.array(Image.open(path).convert("RGB").resize((256, 256)))
    rgb = (matplotlib.colormaps["jet"](np.clip(amap, 0, 1))[..., :3] * 255).astype(np.uint8)
    out = f"{HEAT_DIR}/{name}.png"
    Image.fromarray((0.55 * img + 0.45 * rgb).astype(np.uint8)).save(out); return out

def severity_band(q): return "minor" if q >= 60 else ("major" if q >= 30 else "critical")

def inspect(path, product, batch_id="B000"):
    t0 = time.time()
    r = dict(image_path=str(path), product=product, batch_id=batch_id, anomaly_score=None,
             heatmap=None, defect_type=None, top_class=None)
    if product in LINES:
        s, amap = anomaly_score(path, product)
        low, high = LINES[product]["low"], LINES[product]["high"]
        if s <= low:
            dec, why, conf = "PASS", "below review line", 0.5 + 0.5 * min(1.0, (low - s) / low)
        elif s <= high:
            dec, why, conf = "REVIEW", "borderline anomaly", 0.5
        else:
            dec, why = "REVIEW", "unknown defect"
            conf = 0.5 + 0.5 * min(1.0, (s - high) / max(1e-6, 1.0 - high))
        area = float((amap >= 0.5 * float(amap.max())).mean())
        if dec == "PASS": q, sev = 100 - 20 * min(1.0, s / low), "none"
        else:
            margin = min(1.0, max(0.0, (s - low) / (1 - low)))
            q = 80 - 80 * (0.7 * margin + 0.3 * min(1.0, area / 0.10)); sev = severity_band(q)
        name = f"{product}_{batch_id}_{Path(path).stem}_{uuid.uuid4().hex[:6]}"
        r.update(anomaly_score=round(s, 4), heat_area=round(area, 4), heatmap=save_heatmap(path, amap, name),
                 line_low=round(low, 4), line_high=round(high, 4), model_version=LINES[product]["model"])
    elif product == "steel":
        cls, p = classify_steel(path)
        r.update(top_class=cls, model_version="neu_resnet18_best.pt", min_confidence=STEEL_MIN_CONF)
        if p >= STEEL_MIN_CONF:
            dec, why, r["defect_type"] = "FAIL", f"known defect: {cls}", cls
            q = 100 * (1 - STEEL_W[cls] * p); sev = severity_band(q)
        else:
            dec, why, q, sev = "REVIEW", "unknown defect (low classifier confidence)", None, "unscored"
        conf = p
    else:
        raise ValueError(f"unknown product: {product}")
    r.update(decision=dec, reason=why, confidence=round(float(conf), 3),
             quality_score=None if q is None else round(float(q), 1), severity=sev,
             latency_ms=round((time.time() - t0) * 1000, 1))
    return r

def preload(sample_images=None):
    _steel_model()
    for p in LINES:
        _patchcore(p)
        if sample_images and p in sample_images: anomaly_score(sample_images[p], p)

def _init_db():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL, batch_id TEXT, product TEXT, image_path TEXT, decision TEXT,
        reason TEXT, confidence REAL, anomaly_score REAL, defect_type TEXT, quality_score REAL,
        severity TEXT, model_version TEXT, line_low REAL, line_high REAL, min_confidence REAL,
        heatmap_path TEXT, latency_ms REAL)""")
    con.commit(); con.close()

def db_save(r):
    _init_db(); con = sqlite3.connect(DB)
    cur = con.execute("INSERT INTO items (created_at,batch_id,product,image_path,decision,reason,confidence,"
        "anomaly_score,defect_type,quality_score,severity,model_version,line_low,line_high,min_confidence,"
        "heatmap_path,latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (datetime.datetime.now().isoformat(timespec="seconds"), r["batch_id"], r["product"], r["image_path"],
         r["decision"], r["reason"], r["confidence"], r.get("anomaly_score"), r.get("defect_type"),
         r.get("quality_score"), r.get("severity"), r.get("model_version"), r.get("line_low"),
         r.get("line_high"), r.get("min_confidence"), r.get("heatmap"), r.get("latency_ms")))
    con.commit(); rid = cur.lastrowid; con.close(); return rid
