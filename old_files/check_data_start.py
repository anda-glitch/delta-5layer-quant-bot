from delta_api import DeltaExchangeAPI
import time
from datetime import datetime

api = DeltaExchangeAPI("https://api.india.delta.exchange")
symbol = "BTCUSD"

checks = [
    (1577836800, "2020-01-01"),
    (1609459200, "2021-01-01"),
    (1640995200, "2022-01-01"),
    (1672531200, "2023-01-01"),
    (1704067200, "2024-01-01"),
    (int(time.time()) - 86400, "Yesterday"),
]

for ts, label in checks:
    r = api.get_candles(symbol, "5m", ts, ts + 3600*24) # 1 day of data
    res = r.get("result", [])
    print(f"Check {label}: {len(res)} candles")
    if res:
        print(f"  First candle: {datetime.fromtimestamp(res[0]['time'])}")
