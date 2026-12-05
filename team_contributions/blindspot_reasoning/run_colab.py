"""
run_colab.py -- ONE command for the GPU part (Google Colab). Uses data/blind_spot_multilabel.csv
(upload the whole project folder to Colab).

    !python run_colab.py                       # DeBERTa-v3-base (recommended)
    !python run_colab.py --model roberta-base  # RoBERTa
    !python run_colab.py --head cnn            # your original TextCNN head on top
"""
import argparse
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def run(title, cmd):
    print(f"\n=== {title} ===", flush=True)
    if subprocess.run([sys.executable] + cmd).returncode != 0:
        print(f"\n[STOPPED] '{title}' failed. Copy the error text above and send it to me.")
        sys.exit(1)


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="microsoft/deberta-v3-base")
ap.add_argument("--head", default="cls", choices=["cls", "cnn"])
ap.add_argument("--epochs", default="5")
ap.add_argument("--csv", default="data/blind_spot_multilabel.csv")
args = ap.parse_args()

if not os.path.exists(args.csv):
    sys.exit(f"[STOPPED] {args.csv} not found. Upload the whole project folder including the data folder.")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "sentencepiece", "tiktoken",
                "scikit-learn", "pandas", "matplotlib", "joblib", "scipy"])
try:
    import torch
    print("GPU available:", torch.cuda.is_available(),
          "(in Colab: Runtime > Change runtime type > T4 GPU)" if not torch.cuda.is_available() else "")
except ImportError:
    sys.exit("[STOPPED] torch is not installed. On Colab it is preinstalled; on your PC install it from pytorch.org.")

tag = args.model.split("/")[-1] + "_" + args.head
out = f"models/{tag}"
run("1/4 tokenise", ["preprocess.py", "--csv", args.csv, "--model_name", args.model, "--max_len", "128"])
run("2/4 train", ["train_model.py", "--model_name", args.model, "--head", args.head,
                  "--epochs", args.epochs, "--out", out])
run("3/4 evaluate", ["evaluate.py", "--csv", args.csv, "--model_dir", out])
run("4/4 demo", ["reasoning_engine.py", "--model_dir", out, "--demo", "--out_dir", f"results/{tag}_demo"])
print(f"\nDONE. Download these folders: results/{tag}/  results/{tag}_demo/  models/{tag}/")
