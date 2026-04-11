import pandas as pd
import os

files = [
    ('data/btc_5m_raw.csv', 'data/btc_5m_2020_2026.parquet', '5m'),
    ('data/btc_4h_raw.csv', 'data/btc_4h_2020_2026.parquet', '4h'),
]

for raw, parq, res in files:
    if os.path.exists(raw):
        print(f"Processing {raw}...")
        df = pd.read_csv(raw)
        print(f"  Raw rows: {len(df)}")
        df = df.drop_duplicates(subset=['time']).sort_values('time')
        print(f"  Unique rows: {len(df)}")
        if not df.empty:
            print(f"  Range: {pd.to_datetime(df['time'].min(), unit='s')} to {pd.to_datetime(df['time'].max(), unit='s')}")
        df.to_parquet(parq)
        print(f"  Saved to {parq}")
    else:
        print(f"File {raw} not found.")
