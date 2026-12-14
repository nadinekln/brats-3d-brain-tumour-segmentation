import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/metrics.csv")
    parser.add_argument("--output", default="results/dice_scores.png")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = ["WT_dice", "TC_dice", "ET_dice"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    means = df[required].mean()
    plt.figure(figsize=(7, 4))
    plt.bar(["Whole Tumour", "Tumour Core", "Enhancing Tumour"], means.values)
    plt.ylim(0, 1)
    plt.ylabel("Mean Dice score")
    plt.title("BraTS segmentation performance")
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
