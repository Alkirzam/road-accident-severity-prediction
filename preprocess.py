"""
preprocess.py – merges STATS19 collision, vehicle & casualty CSVs
(no matter what DfT header spellings they use) and writes a cleaned parquet.
Folder layout
6219COMP_Codes/
     data/
       raw/
         
"""

from pathlib import Path
import glob, re, sys
import pandas as pd
import numpy as np

RAW_DIR   = Path("data/raw")
OUT_FILE  = Path("data/accidents_2019_2023.parquet")
DT_COL    = "date_time"

# ── helper to detect available years from collision filenames ─────────
year_pat = re.compile(r"(\d{4})")
YEARS = sorted({
    int(year_pat.search(f).group(1))
    for f in glob.glob(str(RAW_DIR / "*collision*????.csv"))
})
if not YEARS:
    sys.exit("No collision files found in data/raw/")
print(f"Years detected: {YEARS}")

# ── regex to locate accident‑index column regardless of spelling ─────
ID_REGEX = re.compile(r"accident[_\s]*(index|reference)", re.I)

def read_with_index(path: Path, id_only=False) -> pd.DataFrame:
    """Load CSV and rename ID column to 'accident_index'."""
    df = pd.read_csv(path, low_memory=False)
    for col in df.columns:
        if ID_REGEX.fullmatch(col.strip()):
            df.rename(columns={col: "accident_index"}, inplace=True)
            return df[["accident_index"]] if id_only else df
    raise KeyError(f"Accident index column not found in {path.name}")

def pick(pattern: str) -> Path:
    match = glob.glob(str(RAW_DIR / pattern))
    if not match:
        raise FileNotFoundError(f"No file matching {pattern}")
    return Path(match[0])

def load_year(y: int) -> pd.DataFrame:
    print(f"- Loading {y} …")
    acc = read_with_index(pick(f"*collision*{y}*.csv"))
    veh = read_with_index(pick(f"*vehicle*{y}*.csv"),  id_only=True)
    cas = read_with_index(pick(f"*casualty*{y}*.csv"), id_only=True)
    
    # counts
    acc = acc.join(veh.groupby("accident_index").size()
                   .rename("vehicle_count"), on="accident_index")
    acc = acc.join(cas.groupby("accident_index").size()
                   .rename("casualty_count"), on="accident_index")
    
    # datetime features
    if "time" in acc.columns:
        acc["time"] = acc["time"].fillna("00:00")
        acc[DT_COL] = pd.to_datetime(acc["date"] + " " + acc["time"],
                                     format="%d/%m/%Y %H:%M", errors="coerce")
    else:
        acc[DT_COL] = pd.to_datetime(acc["date"], dayfirst=True, errors="coerce")
    
    acc["hour"], acc["weekday"], acc["month"] = \
        acc[DT_COL].dt.hour, acc[DT_COL].dt.dayofweek, acc[DT_COL].dt.month
    
    acc["accident_year"] = y
    acc["serious"] = (acc["accident_severity"] < 3).astype(int)
    
    keep = [
        "serious", "accident_year", "hour", "weekday", "month",
        "speed_limit", "road_type", "weather_conditions", "light_conditions",
        "urban_or_rural_area", "vehicle_count", "casualty_count",
        "accident_index"
    ]
    return acc[[c for c in keep if c in acc.columns]]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features that might improve prediction power."""
    # Time-based features
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_rush_hour"] = df["hour"].apply(lambda h: 1 if h in [7, 8, 9, 16, 17, 18] else 0)
    df["is_night"] = df["hour"].apply(lambda h: 1 if h in range(22, 24) or h in range(0, 5) else 0)
    
    # Season features
    df["season"] = df["month"].apply(lambda m: 
                                    "Winter" if m in [12, 1, 2] else
                                    "Spring" if m in [3, 4, 5] else
                                    "Summer" if m in [6, 7, 8] else
                                    "Fall")
    
    # Interaction features
    if "weather_conditions" in df.columns and "light_conditions" in df.columns:
        df["poor_visibility"] = ((df["weather_conditions"].isin([5, 6, 7, 8])) | 
                                (df["light_conditions"].isin([4, 5, 6, 7]))).astype(int)
    
    # Road and speed features
    if "road_type" in df.columns and "speed_limit" in df.columns:
        # Create an interaction between road type and speed limit
        df["high_speed_roads"] = ((df["speed_limit"] >= 50) & 
                                 (df["road_type"].isin([1, 2, 3]))).astype(int)
    
    # Vehicle related features
    if "vehicle_count" in df.columns:
        df["multi_vehicle"] = (df["vehicle_count"] > 1).astype(int)
        df["many_vehicles"] = (df["vehicle_count"] > 2).astype(int)
    
    # Casualty related features
    if "casualty_count" in df.columns:
        df["multi_casualty"] = (df["casualty_count"] > 1).astype(int)
    
    # Urban/rural differentiation
    if "urban_or_rural_area" in df.columns:
        # Convert to binary if not already
        if df["urban_or_rural_area"].nunique() > 2:
            df["is_urban"] = df["urban_or_rural_area"].apply(
                lambda x: 1 if x == 1 else 0 if x == 2 else np.nan
            )
        else:
            df["is_urban"] = df["urban_or_rural_area"]
    
    print(f"- Added {len(df.columns) - 13} engineered features")
    return df

def main():
    frames = []
    for y in YEARS:
        try:
            frames.append(load_year(y))
        except (FileNotFoundError, KeyError) as e:
            print(f"! {e} – skipping {y}")
    
    if not frames:
        sys.exit("No usable data after scanning all years.")
    
    df = pd.concat(frames, ignore_index=True)
    print(f"- Combined shape: {df.shape}")
    
    # Replace missing values with NaN
    df.replace(-1, np.nan, inplace=True)
    
    # Add engineered features
    df = add_features(df)
    print(f"- Final shape after feature engineering: {df.shape}")
    
    # Create output directory if it doesn't exist
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to parquet
    df.to_parquet(OUT_FILE, index=False)
    print(f"✔ Saved to {OUT_FILE}")

if __name__ == "__main__":
    main()