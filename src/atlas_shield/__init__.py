"""Atlas Shield: multimodal forgery and deepfake detection.

Step 1 covers AI-generated image detection:
    data/      find images on disk, split them, degrade them (compression)
    image/     CLIP feature extraction + linear probe classifier
    eval/      metrics (AUC, accuracy, EER, calibration error)
    experiments.py  random-split and leave-one-generator-out experiments
"""

__version__ = "0.1.0"
