
import pandas as pd

path = "outputs/video_timing_audit.csv"

df = pd.read_csv(path)

print("\n========== TIMING AUDIT ==========")
print("Total videos:", len(df))
print("\nAvailable columns:")
for col in df.columns:
    print("-", col)

print("\n========== COMPLETE VIDEO REPORT ==========")

with pd.option_context(
    "display.max_columns", None,
    "display.max_rows", None,
    "display.width", 250,
    "display.max_colwidth", 60
):
    print(df.to_string(index=False))

df.to_csv(
    "outputs/timing_audit_readable.csv",
    index=False
)

with open("outputs/timing_report.txt", "w", encoding="utf-8") as f:
    f.write(df.to_string(index=False))

print("\nReports saved successfully.")
