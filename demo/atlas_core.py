"""Atlas Shield: AI-generated image and video detector with human-in-the-loop learning.

Roles
  admin  - checks media, gives feedback (approved immediately), imports labelled data in bulk,
           reviews guest feedback, manages guest accounts, retrains and activates models.
  guest  - checks media and gives feedback; the feedback waits for admin approval and is never
           used for training until approved.

How a check works
  Image: several 224x224 views (center, mirrored center, both ends of the long side) -> CLIP
         features -> p(fake) = sigmoid(features . w + b) per view -> average.
  Video: 12 frames spread over the video, center view of each -> average.
  If the views/frames disagree strongly, or the average is between 35% and 65%: NOT SURE.

Learning
  Every analysed item stores its CLIP features, so retraining needs no GPU: the probe is a
  logistic regression refitted on the original Kaggle features + approved feedback in seconds.
  A new model is only used after the admin compares it with the old one and activates it.

Files created next to this script
  users.json        accounts (passwords stored as salted PBKDF2 hashes, never in plain text)
  data/atlas.db     SQLite table of every saved item (who, what, model answer, label, status)
  data/uploads/     copies of saved images and videos
  data/emb/         CLIP features of each saved item (.npy)
  models/active.npz the model in use; models/candidate.npz after retraining; models/archive/
"""

import getpass
import hashlib
import json
import secrets
import shutil
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

HERE = Path(__file__).resolve().parent
DATA, MODELS, FEATS = HERE / "data", HERE / "models", HERE / "features"
UPLOADS, EMB, DB, USERS = DATA / "uploads", DATA / "emb", DATA / "atlas.db", HERE / "users.json"

CLIP_NAME = "openai/clip-vit-large-patch14"
SIZE = 224
LOW, HIGH = 0.35, 0.65     # average between these -> NOT SURE
DISAGREE = 0.40            # views/frames differing by more than this -> NOT SURE
VIDEO_FRAMES = 12
FEEDBACK_WEIGHT = 5.0      # each approved feedback row counts like 5 original rows when retraining
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".3gp"}


# ================================================================ accounts
def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()


def load_users() -> dict:
    return json.loads(USERS.read_text(encoding="utf-8")) if USERS.exists() else {}


def add_user(name: str, password: str, role: str) -> None:
    users = load_users()
    salt = secrets.token_hex(16)
    users[name] = {"role": role, "salt": salt, "hash": _hash(password, salt)}
    USERS.write_text(json.dumps(users, indent=2), encoding="utf-8")


def check_login(name: str, password: str) -> bool:
    user = load_users().get(name)
    return bool(user) and secrets.compare_digest(user["hash"], _hash(password, user["salt"]))


def who(request: gr.Request):
    name = getattr(request, "username", None) if request is not None else None
    return name, load_users().get(name, {}).get("role", "guest")


def first_run_admin() -> None:
    if any(u["role"] == "admin" for u in load_users().values()):
        return
    print("\n=== First run: create the ADMIN account ===")
    name = input("Admin username (Enter = admin): ").strip() or "admin"
    while True:
        pw = getpass.getpass("Admin password (at least 6 characters, hidden while typing): ")
        if len(pw) >= 6 and pw == getpass.getpass("Repeat password: "):
            break
        print("Too short or not the same. Try again.")
    add_user(name, pw, "admin")
    print(f"Admin '{name}' created.\n")


# ================================================================ database
def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def init_storage() -> None:
    for d in (DATA, UPLOADS, EMB, MODELS, MODELS / "archive"):
        d.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY, created TEXT, user TEXT, role TEXT, kind TEXT,
                filename TEXT, stored TEXT, model_verdict TEXT, model_p REAL,
                feedback TEXT, label INTEGER, status TEXT, purpose TEXT)"""
        )


def save_item(user, role, kind, src_path, result, label, feedback, status, purpose) -> str:
    iid = uuid.uuid4().hex[:12]
    stored = UPLOADS / f"{iid}{Path(src_path).suffix.lower() or '.png'}"
    shutil.copy(src_path, stored)
    np.save(EMB / f"{iid}.npy", result["emb"])
    with db() as con:
        con.execute(
            "INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (iid, datetime.now().isoformat(timespec="seconds"), user, role, kind, Path(src_path).name,
             str(stored), result["verdict"], result["p"], feedback, label, status, purpose),
        )
    return iid


# ================================================================ model
def load_active():
    act = MODELS / "active.npz"
    if not act.exists():
        npz, jl = HERE / "probe_weights.npz", MODELS / "image_probe.joblib"
        if npz.exists():
            shutil.copy(npz, act)
        elif jl.exists():
            import joblib

            m = joblib.load(jl)["model"]
            np.savez(act, coef=m.coef_, intercept=m.intercept_)
        else:
            raise SystemExit("Model not found. Put the 'models' folder from atlas_results.zip next to app.py.")
    z = np.load(act)
    return z["coef"].reshape(-1).astype(np.float32), float(z["intercept"].reshape(-1)[0])


STATE = {}
processor = model = None


def embed(images) -> np.ndarray:
    with torch.no_grad():
        px = processor(images=list(images), return_tensors="pt")["pixel_values"]
        e = model(pixel_values=px).image_embeds
        return torch.nn.functional.normalize(e, dim=-1).numpy().astype(np.float32)


def probs(E: np.ndarray, W=None, B=None) -> np.ndarray:
    W = STATE["W"] if W is None else W
    B = STATE["B"] if B is None else B
    return 1.0 / (1.0 + np.exp(-(E @ W + B)))


def make_views(img: Image.Image):
    """[(name, 224x224 view)] covering the whole image at the training scale."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = SIZE / min(w, h)
    r = img.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    rw, rh = r.size
    if rw >= rh:
        c = (rw - SIZE) // 2
        boxes = {"left part": (0, 0, SIZE, SIZE), "center": (c, 0, c + SIZE, SIZE), "right part": (rw - SIZE, 0, rw, SIZE)}
    else:
        c = (rh - SIZE) // 2
        boxes = {"top part": (0, 0, SIZE, SIZE), "center": (0, c, SIZE, c + SIZE), "bottom part": (0, rh - SIZE, SIZE, rh)}
    center = r.crop(boxes["center"])
    views, seen = [("center", center), ("mirrored center", ImageOps.mirror(center))], {boxes["center"]}
    for name, box in boxes.items():
        if box not in seen:
            views.append((name, r.crop(box)))
            seen.add(box)
    return views


def decide(scores) -> tuple:
    p, spread = float(np.mean(scores)), float(np.max(scores) - np.min(scores))
    if spread > DISAGREE or LOW < p < HIGH:
        return "NOT SURE", p, spread
    return ("AI-GENERATED" if p >= HIGH else "REAL"), p, spread


def analyse_image(path, progress=None, base=0.0, span=1.0) -> dict:
    with Image.open(path) as im:
        views = make_views(im)
    embs = []
    for i, (name, view) in enumerate(views):
        if progress is not None:
            progress(base + span * i / len(views), desc=f"Analysing {name} ({i + 1}/{len(views)})")
        embs.append(embed([view])[0])
    E = np.stack(embs)
    scores = probs(E)
    verdict, p, spread = decide(scores)
    return {"kind": "image", "verdict": verdict, "p": p, "spread": spread, "emb": E,
            "details": [(n, float(s)) for (n, _), s in zip(views, scores)]}


def analyse_video(path, progress=None, base=0.0, span=1.0) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        cap.release()
        raise ValueError("Could not read this video. Try converting it to MP4.")
    idx = np.unique(np.linspace(0, total - 1, min(VIDEO_FRAMES, total)).astype(int))
    embs, times = [], []
    for k, i in enumerate(idx):
        if progress is not None:
            progress(base + span * k / len(idx), desc=f"Analysing frame {k + 1}/{len(idx)}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        embs.append(embed([make_views(img)[0][1]])[0])
        times.append(i / fps)
    cap.release()
    if not embs:
        raise ValueError("No frames could be read from this video.")
    E = np.stack(embs)
    scores = probs(E)
    verdict, p, spread = decide(scores)
    return {"kind": "video", "verdict": verdict, "p": p, "spread": spread, "emb": E,
            "details": [(f"{t:.1f}s", float(s)) for t, s in zip(times, scores)]}


def analyse_any(path, progress=None, base=0.0, span=1.0) -> dict:
    if Path(path).suffix.lower() in VIDEO_EXT:
        return analyse_video(path, progress, base, span)
    return analyse_image(path, progress, base, span)


# ================================================================ result card
COLORS = {"AI-GENERATED": "#d64545", "REAL": "#2f9e66", "NOT SURE": "#d99a1e"}
TEXT = {
    "AI-GENERATED": "This is likely generated by AI.",
    "REAL": "This is likely real.",
    "NOT SURE": "The model is not confident. Look for other evidence before trusting this.",
}


def card(res: dict) -> str:
    color, v = COLORS[res["verdict"]], res["verdict"]
    if res["kind"] == "video":
        strip = "".join(
            f"<div class='frame' title='{t}: {s:.0%} AI' style='background:{COLORS['AI-GENERATED'] if s >= HIGH else COLORS['REAL'] if s <= LOW else COLORS['NOT SURE']}'></div>"
            for t, s in res["details"]
        )
        detail = f"<div class='strip'>{strip}</div><div class='hint'>Each block is one frame, start to end (hover for the score).</div>"
        what = "frames"
    else:
        rows = "".join(f"<tr><td>{n}</td><td style='text-align:right'>{s:.0%} AI</td></tr>" for n, s in res["details"])
        detail = f"<details><summary>What the model looked at ({len(res['details'])} views)</summary><table class='views'>{rows}</table></details>"
        what = "views"
    note = (f"<p class='note'>The {what} disagree (spread {res['spread']:.0%}), so the answer is NOT SURE.</p>"
            if res["spread"] > DISAGREE else "")
    return f"""<div class='card' style='border-color:{color}'>
  <div class='verdict' style='color:{color}'>{v}</div><div class='sub'>{TEXT[v]}</div>
  <div class='bar'><div class='fill' style='width:{res['p'] * 100:.0f}%;background:{color}'></div></div>
  <div class='pct'>AI probability: <b>{res['p']:.0%}</b></div>{note}{detail}</div>"""


# ================================================================ check + feedback
def run_check(path, progress=gr.Progress()):
    if not path:
        return "<div class='card'>Upload a file first.</div>", None, ""
    try:
        progress(0, desc="Preparing")
        res = analyse_any(path, progress)
        progress(1.0, desc="Done")
    except Exception as exc:
        return f"<div class='card'>Error: {exc}</div>", None, ""
    return card(res), {"path": path, "res": res}, "Is this answer right? Your feedback helps the model learn."


def give_feedback(last, right: bool, request: gr.Request):
    if not last:
        return "Analyse a file first.", None
    name, role = who(request)
    res = last["res"]
    leaning = 1 if res["p"] >= 0.5 else 0          # for NOT SURE we judge the leaning
    label = leaning if right else 1 - leaning
    status = "approved" if role == "admin" else "pending"
    save_item(name, role, res["kind"], last["path"], res, label, "right" if right else "wrong", status, "train")
    truth = "AI-generated" if label else "real"
    if role == "admin":
        msg = f"Saved as **{truth}** and approved. It will be used at the next retraining."
    else:
        msg = f"Thank you! Saved as **{truth}**. An admin will review it before the model learns from it."
    return msg, None   # clear the state so the same result is not sent twice


# ================================================================ admin: import, review, accounts
def admin_only(request):
    name, role = who(request)
    return role == "admin", name


def import_files(paths, label_choice, test_only, request: gr.Request, progress=gr.Progress()):
    ok, name = admin_only(request)
    if not ok:
        return "Admins only."
    if not paths:
        return "Select some files first."
    label = 1 if label_choice == "AI-generated" else 0
    purpose = "test" if test_only else "train"
    done = correct = 0
    errors = []
    for k, path in enumerate(paths):
        try:
            res = analyse_any(path, progress, base=k / len(paths), span=1 / len(paths))
            save_item(name, "admin", res["kind"], path, res, label, "import", "approved", purpose)
            done += 1
            correct += int((res["p"] >= 0.5) == bool(label))
        except Exception as exc:
            errors.append(f"{Path(path).name}: {exc}")
    progress(1.0, desc="Done")
    kind = "real" if label == 0 else "AI-generated"
    msg = (f"Imported **{done}** files as **{kind}** ({'test set only' if test_only else 'training'}).\n\n"
           f"The current model already got **{correct}/{done}** of them right (leaning).")
    if errors:
        msg += "\n\nProblems:\n" + "\n".join(f"- {e}" for e in errors)
    return msg


def stats_md() -> str:
    with db() as con:
        rows = con.execute(
            "SELECT status, purpose, label, COUNT(*) n FROM items GROUP BY status, purpose, label").fetchall()
    c = {(r["status"], r["purpose"], r["label"]): r["n"] for r in rows}
    g = lambda s, p, l: c.get((s, p, l), 0)
    pending = sum(n for (s, _, _), n in c.items() if s == "pending")
    return (f"| | real | AI |\n|---|---|---|\n"
            f"| approved for training | {g('approved', 'train', 0)} | {g('approved', 'train', 1)} |\n"
            f"| test set only | {g('approved', 'test', 0)} | {g('approved', 'test', 1)} |\n\n"
            f"Guest feedback waiting for review: **{pending}**")


def next_pending(request: gr.Request):
    ok, _ = admin_only(request)
    empty = (gr.update(value=None, visible=False), gr.update(value=None, visible=False))
    if not ok:
        return *empty, "Admins only.", None
    with db() as con:
        r = con.execute("SELECT * FROM items WHERE status='pending' ORDER BY created LIMIT 1").fetchone()
    if r is None:
        return *empty, "No guest feedback waiting.", None
    said = "AI-generated" if r["label"] else "real"
    info = (f"**From:** {r['user']} · **{r['created']}**\n\n**Model said:** {r['model_verdict']} "
            f"({r['model_p']:.0%} AI) · **Guest says it is:** {said} (answer was {r['feedback']})")
    is_video = r["kind"] == "video"
    return (gr.update(value=None if is_video else r["stored"], visible=not is_video),
            gr.update(value=r["stored"] if is_video else None, visible=is_video), info, r["id"])


def review(item_id, approve: bool, request: gr.Request):
    ok, _ = admin_only(request)
    if ok and item_id:
        with db() as con:
            con.execute("UPDATE items SET status=? WHERE id=?", ("approved" if approve else "rejected", item_id))
    return next_pending(request)


def add_guest(user, pw, request: gr.Request):
    ok, _ = admin_only(request)
    if not ok:
        return "Admins only.", users_table()
    user = (user or "").strip()
    if not user or len(pw or "") < 6:
        return "Give a username and a password of at least 6 characters.", users_table()
    if user in load_users():
        return f"'{user}' already exists.", users_table()
    add_user(user, pw, "guest")
    return f"Guest '{user}' created.", users_table()


def users_table():
    return [[n, u["role"]] for n, u in load_users().items()]


# ================================================================ admin: retrain
def _base_split():
    """Original Kaggle features, split 80/20 with a fixed seed. Returns (Xtr, ytr, Xte, yte) or None."""
    clean = FEATS / "clean.npz"
    if not clean.exists():
        return None
    z = np.load(clean)
    X, src, paths = z["features"], z["sources"].astype(str), z["paths"].astype(str)
    y = (src != "real").astype(int)
    perm = np.random.default_rng(0).permutation(len(y))
    te, tr = perm[: len(y) // 5], perm[len(y) // 5:]
    Xtr, ytr = [X[tr]], [y[tr]]
    aug = FEATS / "train_aug.npz"
    if aug.exists():
        a = np.load(aug)
        keep = np.isin(a["paths"].astype(str), paths[tr])
        Xtr.append(a["features"][keep])
        ytr.append((a["sources"].astype(str)[keep] != "real").astype(int))
    return np.concatenate(Xtr), np.concatenate(ytr), X[te], y[te]


def _feedback(purpose):
    with db() as con:
        rows = con.execute("SELECT id, label FROM items WHERE status='approved' AND purpose=?", (purpose,)).fetchall()
    X, y = [], []
    for r in rows:
        e = np.load(EMB / f"{r['id']}.npy")
        X.append(e)
        y.append(np.full(len(e), r["label"]))
    if not X:
        return None, None, 0
    return np.concatenate(X), np.concatenate(y), len(rows)


def _scores(X, y, W, B):
    from sklearn.metrics import roc_auc_score

    p = probs(X, W, B)
    acc = float(((p >= 0.5) == y).mean())
    real = y == 0
    false_alarm = float((p[real] >= 0.5).mean()) if real.any() else float("nan")
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return auc, acc, false_alarm


def retrain(request: gr.Request, progress=gr.Progress()):
    ok, _ = admin_only(request)
    if not ok:
        return "Admins only."
    from sklearn.linear_model import LogisticRegression

    progress(0.1, desc="Loading data")
    base = _base_split()
    Xf, yf, n_items = _feedback("train")
    Xt, yt, n_test = _feedback("test")
    parts_X, parts_y, parts_w = [], [], []
    if base:
        parts_X.append(base[0]); parts_y.append(base[1]); parts_w.append(np.ones(len(base[1])))
    if Xf is not None:
        parts_X.append(Xf); parts_y.append(yf); parts_w.append(np.full(len(yf), FEEDBACK_WEIGHT))
    if not parts_X:
        return "No training data. Copy the 'features' folder from atlas_results.zip next to app.py, or import data."
    X, y, w = np.concatenate(parts_X), np.concatenate(parts_y), np.concatenate(parts_w)
    if len(np.unique(y)) < 2:
        return "Need both real and AI examples to train."
    progress(0.4, desc=f"Training on {len(y)} rows")
    clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
    clf.fit(X, y, sample_weight=w)
    newW, newB = clf.coef_.reshape(-1).astype(np.float32), float(clf.intercept_[0])
    np.savez(MODELS / "candidate.npz", coef=clf.coef_, intercept=clf.intercept_)
    progress(0.8, desc="Comparing old and new model")

    def row(name, X_, y_):
        o, n = _scores(X_, y_, STATE["W"], STATE["B"]), _scores(X_, y_, newW, newB)
        f = lambda v: "-" if np.isnan(v) else f"{v:.3f}"
        return (f"| {name} | {f(o[0])} → **{f(n[0])}** | {f(o[1])} → **{f(n[1])}** "
                f"| {f(o[2])} → **{f(n[2])}** |")

    lines = ["| Test set | AUC (old → new) | Accuracy (old → new) | Real called AI (old → new) |", "|---|---|---|---|"]
    if base:
        lines.append(row(f"Original test split ({len(base[3])} images)", base[2], base[3]))
    if Xt is not None:
        lines.append(row(f"Your real-world test set ({n_test} files)", Xt, yt))
    progress(1.0, desc="Done")
    return (f"Trained a **candidate** model on {len(y)} rows ({n_items} approved feedback files, "
            f"each weighted ×{FEEDBACK_WEIGHT:g}).\n\n" + "\n".join(lines) +
            "\n\nHigher AUC and accuracy are better; lower 'Real called AI' is better. "
            "The old model saw the original test split during training on Kaggle, so its score there is optimistic. "
            "The real-world test set is the fair comparison. If the new model is better, click **Use the new model**.")


def activate(request: gr.Request):
    ok, _ = admin_only(request)
    if not ok:
        return "Admins only."
    cand = MODELS / "candidate.npz"
    if not cand.exists():
        return "Retrain first."
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy(MODELS / "active.npz", MODELS / "archive" / f"model_before_{stamp}.npz")
    shutil.move(cand, MODELS / "active.npz")
    STATE["W"], STATE["B"] = load_active()
    return f"New model is now active. The previous one was archived as model_before_{stamp}.npz."


# ================================================================ page
CSS = """
.header {text-align:center; padding:14px 0 4px}
.header h1 {font-size:2.2em; margin:0; letter-spacing:2px}
.header p {opacity:.75; margin:6px 0 0}
.card {border:3px solid #999; border-radius:16px; padding:20px; text-align:center}
.verdict {font-size:2em; font-weight:800; letter-spacing:1px}
.sub {margin:6px 0 14px; opacity:.85}
.bar {height:14px; background:#e6e6e6; border-radius:8px; overflow:hidden}
.fill {height:100%; border-radius:8px}
.pct {margin-top:8px}
.note {color:#b07800; margin-top:8px}
.views {margin:8px auto; min-width:220px}
details {margin-top:12px; text-align:left}
.strip {display:flex; gap:3px; margin-top:14px}
.frame {flex:1; height:26px; border-radius:4px}
.hint {font-size:.85em; opacity:.7; margin-top:4px}
.limits {font-size:.9em; opacity:.8}
"""
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
LIMITS = """**Limits of this early version:** the model (v3) was trained on about 14,000 images: real photos from
4 sources plus fakes from 90 AI generators (2021-2026). On generators it had never seen, it caught about 9 in 10
fakes and called about 1 in 7 real photos fake, more often sharp modern camera photos. It can also be wrong on edited photos. Videos are judged frame by
frame, so face-swap deepfakes may be missed. Do not use it alone to make decisions about a person."""


def check_tab(kind):
    with gr.Row():
        with gr.Column():
            if kind == "image":
                inp = gr.Image(type="filepath", label="Image to check", height=360)
            else:
                inp = gr.Video(label="Video to check", height=360)
            btn = gr.Button("Analyse", variant="primary", size="lg")
        with gr.Column():
            out = gr.HTML("<div class='card'>The result will appear here.</div>")
            ask = gr.Markdown("")
            with gr.Row():
                right = gr.Button("✔ Right", variant="secondary")
                wrong = gr.Button("✘ Wrong", variant="stop")
            fb = gr.Markdown("")
    last = gr.State(None)
    btn.click(run_check, inputs=inp, outputs=[out, last, ask]).then(lambda: "", outputs=fb)
    right.click(lambda s, r: give_feedback(s, True, r), inputs=[last], outputs=[fb, last])
    wrong.click(lambda s, r: give_feedback(s, False, r), inputs=[last], outputs=[fb, last])


def build():
    try:
        demo = gr.Blocks(theme=THEME, css=CSS, title="Atlas Shield")
        launch_kw = {}
    except TypeError:  # newer Gradio takes theme/css in launch()
        demo = gr.Blocks(title="Atlas Shield")
        launch_kw = {"theme": THEME, "css": CSS}

    with demo:
        gr.HTML("<div class='header'><h1>ATLAS SHIELD</h1><p>Is this image or video real, or made by AI?</p></div>")
        user_line = gr.Markdown("")
        with gr.Tab("Check image"):
            check_tab("image")
        with gr.Tab("Check video"):
            check_tab("video")
        with gr.Tab("Admin"):
            not_admin = gr.Markdown("This page is for the admin only.")
            with gr.Column(visible=False) as admin_col:
                with gr.Accordion("1. Add training data (your gathered photos and videos)", open=True):
                    files = gr.File(file_count="multiple", type="filepath",
                                    file_types=["image"] + sorted(VIDEO_EXT), label="Select or drag in files")
                    with gr.Row():
                        label = gr.Radio(["Real", "AI-generated"], value="Real", label="These files are")
                        test_only = gr.Checkbox(label="Test set only (never used for training)")
                    imp_btn = gr.Button("Import", variant="primary")
                    imp_out = gr.Markdown("")
                    imp_btn.click(import_files, inputs=[files, label, test_only], outputs=imp_out)
                with gr.Accordion("2. Review guest feedback", open=False):
                    load_btn = gr.Button("Show next waiting item")
                    prev_img = gr.Image(visible=False, height=300, label="Image")
                    prev_vid = gr.Video(visible=False, height=300, label="Video")
                    prev_info = gr.Markdown("")
                    cur_id = gr.State(None)
                    with gr.Row():
                        ok_btn = gr.Button("Approve", variant="primary")
                        no_btn = gr.Button("Reject", variant="stop")
                    outs = [prev_img, prev_vid, prev_info, cur_id]
                    load_btn.click(next_pending, outputs=outs)
                    ok_btn.click(lambda i, r: review(i, True, r), inputs=cur_id, outputs=outs)
                    no_btn.click(lambda i, r: review(i, False, r), inputs=cur_id, outputs=outs)
                with gr.Accordion("3. Retrain the model", open=False):
                    stats = gr.Markdown("")
                    gr.Button("Refresh numbers").click(stats_md, outputs=stats)
                    with gr.Row():
                        rt_btn = gr.Button("Retrain (on my laptop)", variant="primary")
                        act_btn = gr.Button("Use the new model")
                    rt_out = gr.Markdown("")
                    rt_btn.click(retrain, outputs=rt_out)
                    act_btn.click(activate, outputs=rt_out)
                with gr.Accordion("4. Guest accounts", open=False):
                    with gr.Row():
                        g_user = gr.Textbox(label="New guest username")
                        g_pw = gr.Textbox(label="Password (min 6)", type="password")
                    g_btn = gr.Button("Create guest")
                    g_out = gr.Markdown("")
                    g_table = gr.Dataframe(headers=["user", "role"], value=users_table, interactive=False)
                    g_btn.click(add_guest, inputs=[g_user, g_pw], outputs=[g_out, g_table])
        gr.Markdown(LIMITS, elem_classes="limits")

        def on_load(request: gr.Request):
            name, role = who(request)
            line = f"Logged in as **{name}** ({role}) · <a href='/logout'>Log out</a>"
            is_admin = role == "admin"
            return line, gr.update(visible=is_admin), gr.update(visible=not is_admin), stats_md() if is_admin else ""

        demo.load(on_load, outputs=[user_line, admin_col, not_admin, stats])
    return demo, launch_kw


if __name__ == "__main__":
    init_storage()
    first_run_admin()
    STATE["W"], STATE["B"] = load_active()
    print(f"Detector loaded: {STATE['W'].size} weights + 1 bias. Loading CLIP...")
    processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME).eval()
    demo, launch_kw = build()
    print("Open http://127.0.0.1:7860 in your browser and log in.")
    demo.launch(auth=check_login, auth_message="Atlas Shield: log in as admin or guest", **launch_kw)
