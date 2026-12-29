"""EduScribe: AI-Powered Lecture Accessibility Assistant."""

import os

# Force PyTorch-only mode to prevent Transformers from importing system TensorFlow/Keras 3
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Avoid flaky hf_xet stream decode errors and noisy Windows symlink warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

__version__ = "0.1.0"
__app_name__ = "EduScribe"