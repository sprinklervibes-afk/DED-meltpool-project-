
import pandas as pd

df = pd.read_csv("outputs/video_timing_audit.csv")

print("\nTOTAL VIDEOS:", len(df))
print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

for i, row in df.iterrows():
    print(f"\n{'='*55}")
    print("VIDEO:", i + 1)

    for col in df.columns:
        print(f"{col}: {row[col]}")

print("\nReport inspection completed.")
