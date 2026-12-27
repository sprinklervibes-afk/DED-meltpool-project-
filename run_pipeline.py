import argparse, sys
from pathlib import Path
from src.pipeline import run_metadata, extract_frames, process_frames, extract_features, correlation, anomaly

def main():
    p=argparse.ArgumentParser(description="DED melt pool analysis pipeline")
    p.add_argument("--step", choices=["metadata","extract","process","features","correlation","anomaly","all"], default="all")
    p.add_argument("--sample-fps", type=float, default=1.0)
    args=p.parse_args()
    steps = {
      "metadata": lambda: run_metadata(),
      "extract": lambda: extract_frames(args.sample_fps),
      "process": lambda: process_frames(),
      "features": lambda: extract_features(),
      "correlation": lambda: correlation(),
      "anomaly": lambda: anomaly()
    }
    order=["metadata","extract","process","features","correlation","anomaly"]
    if args.step=="all":
        for s in order:
            print(f"\n===== {s.upper()} ====="); steps[s]()
    else:
        steps[args.step]()
    print("\nFinished. Check the outputs/ folder.")

if __name__=="__main__":
    main()
