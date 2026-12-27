
import pandas as pd
from pathlib import Path

file = Path("outputs/frame_extraction_manifest.csv")

df = pd.read_csv(file)

print("TOTAL EXTRACTED IMAGES:", len(df))
print("\nAVAILABLE COLUMNS:")
print(df.columns.tolist())

print("\nIMAGES PER VIDEO:")

result = df.groupby("video_filename").size()

print(result.to_string())

print("\nTOTAL VIDEOS:", len(result))
print("TOTAL IMAGES:", result.sum())
