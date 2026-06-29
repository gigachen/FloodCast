import pandas as pd
import os

TRIMMED = "Dataset/Trimmed Dataset"
OUTPUT  = "Dataset/Merged Dataset"
os.makedirs(OUTPUT, exist_ok=True)

flood = pd.read_csv(f"{TRIMMED}/flood_indicator_monthly.csv", sep=";")
flood["date"] = pd.to_datetime(flood["dt"], dayfirst=True).dt.to_period("M")
flood = flood.rename(columns={"SUM(jumlah_kejadian)": "flood_count"})
flood = flood[["date", "flood_count"]]

rain = pd.read_csv(f"{TRIMMED}/idn_rainfall_monthly.csv", sep=";")
rain["date"] = pd.to_datetime(rain["date"].str.strip(), format="%Y-%m").dt.to_period("M")

num_cols = ["rfh", "rfh_avg", "r1h", "r1h_avg", "r3h", "r3h_avg", "rfq", "r1q", "r3q"]
for col in num_cols:
    rain[col] = rain[col].astype(str).str.replace(",", ".", regex=False).astype(float)

rain = rain[["date"] + num_cols]

oni = pd.read_csv(f"{TRIMMED}/oni.csv")
oni.columns = oni.columns.str.strip()
oni["date"] = pd.to_datetime(oni["Date"]).dt.to_period("M")
oni = oni[["date", "ONI"]]

soi = pd.read_csv(f"{TRIMMED}/soi.csv", sep=";")
soi.columns = soi.columns.str.strip()
soi["date"] = pd.to_datetime(soi["Date"], dayfirst=True).dt.to_period("M")
soi = soi[["date", "SOI"]]

dmi = pd.read_csv(f"{TRIMMED}/dmi.csv")
dmi.columns = dmi.columns.str.strip()
dmi["date"] = pd.to_datetime(dmi["Date"]).dt.to_period("M")
dmi = dmi[["date", "DMI"]]

merged = flood
for df, name in [(rain, "rainfall"), (oni, "ONI"), (soi, "SOI"), (dmi, "DMI")]:
    merged = merged.merge(df, on="date", how="inner")
    print(f"After merging {name}: {len(merged)} rows")

merged["date"] = merged["date"].dt.to_timestamp().dt.strftime("%Y-%m")
merged = merged.sort_values("date").reset_index(drop=True)

out_path = f"{OUTPUT}/merged_dataset.csv"
merged.to_csv(out_path, index=False)

print(f"\nSaved → {out_path}")
print(f"Shape : {merged.shape}")
print(f"Columns: {list(merged.columns)}")
print(f"\nPreview:\n{merged.head(3).to_string()}")
