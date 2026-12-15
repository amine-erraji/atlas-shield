# Atlas Shield: public demo

A web page where anyone can upload an image or a short video and get **REAL**, **AI-GENERATED** or **NOT SURE**.
No login, and nothing is saved: each file is analysed and then discarded.

| File | What it is |
|---|---|
| `app.py` | The public demo page (Gradio) |
| `atlas_core.py` | The detector: CLIP views, video frames, NOT SURE rule |
| `probe_weights.npz` | The trained linear probe (768 weights + bias): model v3, trained on GenImage + OpenFake (90 generators) |
| `requirements.txt` | Libraries |

## Run it on your laptop

```bash
pip install -r requirements.txt
python app.py          # then open http://127.0.0.1:7860
```

The first start downloads CLIP ViT-L/14 (about 1.7 GB) through hf-mirror.com, which works in China.

## Put it online (ModelScope 创空间)

Create a Gradio 创空间 and upload the four files above. ModelScope starts `app.py` automatically.
