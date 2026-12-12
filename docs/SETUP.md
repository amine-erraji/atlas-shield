# Setup

Two ways to run the project. **Start with Option A today** (no installation),
and set up Option B in parallel for the long run.

---

## Option A — Kaggle (start today, free NVIDIA GPU)

1. Create a Kaggle account and verify your phone number (needed for GPU).
2. Kaggle → **Datasets → New dataset** → upload `atlas-shield.zip` (this project).
3. Upload your images the same way as a second dataset, already in the
   `real/` + `fake/<generator>/` layout.
4. Kaggle → **Code → New notebook** → right panel: *Accelerator = GPU T4 x2*,
   *Internet = On*, then **Add input** → both datasets.
5. In the first cell (run `!ls /kaggle/input/*` first: Kaggle unzips uploads, so
   adjust the path below to where the `atlas-shield` folder actually is):

```python
!cp -r /kaggle/input/<your-zip-dataset-name>/atlas-shield /kaggle/working/
%cd /kaggle/working/atlas-shield
!pip install -q -e ".[ml,dev]"
!python scripts/check_gpu.py
!pytest -q
```

6. Then run the commands from the README, with
   `--data /kaggle/input/<your-images-dataset-name>`.
7. Before the session ends, download `features/`, `runs/` and `models/`
   (right panel → Output), or the results are lost.

---

## Option B — Your laptop (Ubuntu + ROCm, AMD RX 6800M)

Your GPU is RDNA2 (gfx1031). AMD's official PyTorch builds do not list it, but
on Linux it works with one environment variable that makes ROCm treat it as
a supported RDNA2 chip.

1. **Back up your files**, then install **Ubuntu 24.04 LTS** as dual boot next to
   Windows (leave at least 150 GB for Ubuntu: datasets are big).
2. Install AMD's GPU driver + ROCm by following AMD's official
   "ROCm installation for Linux" guide for your Ubuntu version. Then:

```bash
sudo usermod -aG render,video $USER     # log out and back in after this
echo 'export HSA_OVERRIDE_GFX_VERSION=10.3.0' >> ~/.bashrc
source ~/.bashrc
rocminfo | grep gfx                     # should list gfx1031
```

3. Python environment and PyTorch for ROCm. Get the exact install command from
   the selector on pytorch.org (choose Linux → Pip → Python → **ROCm**):

```bash
sudo apt install -y python3-venv git
python3 -m venv ~/venvs/atlas-shield
source ~/venvs/atlas-shield/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url <ROCm URL from pytorch.org>
```

4. Install the project and check the GPU:

```bash
cd atlas-shield
pip install -e ".[ml,dev]"
python scripts/check_gpu.py     # GPU available: True, name: AMD Radeon RX 6800M
pytest -q
```

### If something fails

- `GPU available: False` → check `echo $HSA_OVERRIDE_GFX_VERSION` prints `10.3.0`,
  and that you logged out after `usermod`.
- Crash with `invalid device function` or `HIP error` → the PyTorch ROCm version and
  the installed ROCm do not match; reinstall PyTorch for the ROCm version `rocminfo` reports.
- Anything else → copy the **full** error into the chat.

Even with no GPU at all, everything still runs on CPU; feature extraction is just slower.
