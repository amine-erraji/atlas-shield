import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # CLIP download works from China

"""Atlas Shield - public demo (no login, nothing is saved).

Reuses the detector from app.py (same CLIP model, same views, same NOT SURE rule) but:
  - anyone can use it, no account needed
  - uploaded files are analysed in memory and never stored
  - no feedback, no admin tools, no retraining

Needs next to this file: atlas_core.py and probe_weights.npz (or models/image_probe.joblib).
Run locally:  python app.py   then open http://127.0.0.1:7860
"""
import gradio as gr
import torch
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

import atlas_core as core  # the detector functions (copy of the full app)

DISCLAIMER = """**Student research demo.** Atlas Shield is a bachelor capstone project
(Shandong University of Technology). It can be wrong, especially on modern phone photos, new AI tools and
edited photos. Do not use it alone to make decisions about a person.

**Privacy:** your file is analysed and then discarded. Nothing is saved.

Code: [github.com/amine-erraji/atlas-shield](https://github.com/amine-erraji/atlas-shield)"""


def check(path, progress=gr.Progress()):
    if not path:
        return "<div class='card'>Upload a file first.</div>"
    try:
        progress(0, desc="Preparing")
        res = core.analyse_any(path, progress)
        progress(1.0, desc="Done")
    except Exception as exc:
        return f"<div class='card'>Error: {exc}</div>"
    return core.card(res)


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
    btn.click(check, inputs=inp, outputs=out)


def build():
    if int(gr.__version__.split(".")[0]) >= 6:  # Gradio 6 takes theme/css in launch()
        demo = gr.Blocks(title="Atlas Shield")
        launch_kw = {"theme": core.THEME, "css": core.CSS}
    else:
        demo = gr.Blocks(theme=core.THEME, css=core.CSS, title="Atlas Shield")
        launch_kw = {}
    with demo:
        gr.HTML("<div class='header'><h1>ATLAS SHIELD</h1><p>Is this image or video real, or made by AI?</p></div>")
        with gr.Tab("Check image"):
            check_tab("image")
        with gr.Tab("Check video"):
            check_tab("video")
        gr.Markdown(core.LIMITS, elem_classes="limits")
        gr.Markdown(DISCLAIMER, elem_classes="limits")
    return demo, launch_kw


if __name__ == "__main__":
    core.MODELS.mkdir(parents=True, exist_ok=True)
    core.STATE["W"], core.STATE["B"] = core.load_active()
    core.processor = CLIPImageProcessor.from_pretrained(core.CLIP_NAME)
    core.model = CLIPVisionModelWithProjection.from_pretrained(core.CLIP_NAME).eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    demo, launch_kw = build()
    share = os.environ.get("ATLAS_SHARE") == "1"   # set ATLAS_SHARE=1 for a temporary public link (72 h)
    demo.queue(max_size=20).launch(server_name="0.0.0.0", server_port=7860, share=share, **launch_kw)
