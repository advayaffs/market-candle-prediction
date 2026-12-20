"""Download daily Nifty 50 candles into data/nifty50_daily.csv.

Source: github.com/BennyThadikaran/eod2_data, a community copy of NSE daily
reports. Only the OHLCV columns are kept.
"""
import csv
import io
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/BennyThadikaran/eod2_data/main/daily/nifty%2050.csv"

if __name__ == "__main__":
    text = urlopen(URL).read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    Path("data").mkdir(exist_ok=True)
    with open("data/nifty50_daily.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for r in rows:
            writer.writerow([r["Date"], r["Open"], r["High"], r["Low"], r["Close"], r["Volume"]])
    print(f"saved {len(rows)} days to data/nifty50_daily.csv")
