"""
Long-Term Buy-and-Write Candidate Screener
============================================

What this does
---------------
This finds decent long-term stocks that ALSO have a healthy, liquid options
market - so you can buy shares and write calls against them whenever you
decide to, at whatever strike makes sense at the time. It does not pick a
specific strike for you; that's a decision you make later, trade by trade.

For each ticker, this script:

  1. Checks stock-level fundamentals (price, market cap, beta, analyst
     rating, average volume, exchange) - the "is this a decent long-term
     stock" pass.
  2. Confirms it actually has an options chain, and pulls the expiration
     closest to ~2 months out just to sample the chain's liquidity (this
     is NOT locking you into that expiration - it's just a representative
     snapshot).
  3. Checks the at-the-money (ATM) call - the strike closest to the
     current price - for a reasonable bid-ask spread and enough open
     interest. This is a stand-in for "is this stock's options market
     tradeable in general," since the ATM strike is usually the most
     active one.
  4. Sums open interest across the ENTIRE call chain at that expiration,
     as a broader check that there's real trading activity in this
     stock's options, not just one strike.
  5. Flags any earnings date inside that expiration window, for awareness.
  6. Writes everything that passes to a CSV, sorted by total call open
     interest (a rough proxy for "most actively-optioned stocks first").

Data source
-----------
Uses `yfinance`, which pulls free (delayed) data from Yahoo Finance. No API
key needed. Data quality/availability can be spotty for small caps, so treat
this as a first-pass filter, not gospel - always check the live chain in
your broker before placing a trade.

Setup
-----
    pip install yfinance pandas scipy requests

Usage
-----
Two ways to give it tickers to check:

  A) Manual list (default): put tickers in tickers.txt (one per line, or a
     Finviz CSV export with a 'Ticker' column), leave AUTO_DISCOVER_UNIVERSE
     = False.

  B) Auto-discovery: set AUTO_DISCOVER_UNIVERSE = True in CONFIG. The script
     then downloads NASDAQ's free public list of every NYSE/Nasdaq stock,
     filters out ETFs/warrants/units/test issues, shuffles it, and screens
     a random sample directly - no manual ticker list needed. Start with a
     low MAX_TICKERS_TO_SCAN (e.g. 300-500) to gauge how long a full run
     takes on your machine before raising it toward the full market
     (~6000+).

Either way:
1. Edit the CONFIG section below (filters, ticker source).
2. Run:  py covered_call_screener.py
3. Open the output CSV (default: covered_call_candidates.csv).

This is a research/filtering tool, not investment advice. Verify every
number against your broker's live data before trading, and remember
Yahoo's data can be delayed or occasionally wrong (especially IV/OI on
thinly traded small caps). A full-market auto-discovery run can take a
long time and may hit Yahoo rate limits if SCAN_THREADS is set too high.
"""

import math
import sys
import random
import time
from datetime import datetime, date
from dataclasses import dataclass
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

try:
    import requests
except ImportError:
    requests = None  # only needed for AUTO_DISCOVER_UNIVERSE

try:
    import yfinance as yf
except ImportError:
    sys.exit("Missing dependency. Run: pip install yfinance pandas scipy")

try:
    from scipy.stats import norm
except ImportError:
    sys.exit("Missing dependency. Run: pip install scipy")


# ============================== CONFIG ======================================

TICKER_FILE = "tickers.txt"           # .txt (one ticker/line) or a Finviz
                                        # CSV export (needs a 'Ticker' column)
OUTPUT_FILE = "long_term_writeable_stocks.csv"

# Set to True to have the script pull its OWN list of every NYSE/Nasdaq
# stock (a few thousand tickers) instead of reading TICKER_FILE. It applies
# your fundamental filters to that full list before doing anything with
# options, so most tickers get eliminated cheaply in the first pass.
AUTO_DISCOVER_UNIVERSE = True

# Safety cap so a first run doesn't take all night. Full market scans take
# a while since each ticker is its own network request - start small
# (e.g. 300-500) to see how long it takes on your machine, then raise it.
MAX_TICKERS_TO_SCAN = 500    # randomly select this many tickers for this run

# Quick first pass: downloads prices/volumes for hundreds of tickers per
# request and drops anything outside your price range or under your volume
# minimum BEFORE the slow per-ticker lookups. Much faster overall.
PREFILTER_BY_PRICE_VOLUME = False
PREFILTER_CHUNK_SIZE = 100

# After the pre-filter, only this many survivors get the slow full checks
# (beta, rating, options chain). Raise for more coverage, lower for speed.
MAX_FULL_CHECKS = 250

# How many tickers to check at once. Higher = faster, but Yahoo's free data
# throttles aggressive traffic ("rate limited" / "Too Many Requests"). Keep
# this LOW (2-3). If you still get rate limited, set it to 1.
SCAN_THREADS = 5

# Pause (seconds) before each ticker's first request, per thread.
REQUEST_DELAY_SECONDS = 0.2

# If Yahoo says "rate limited", wait and retry this many times before
# giving up on that ticker. Each retry waits longer than the last.
RATE_LIMIT_RETRIES = 3
RATE_LIMIT_WAIT_SECONDS = 20

# --- Stock-level filters ---
MIN_PRICE = 5.0
MAX_PRICE = 30.0
MIN_MARKET_CAP = 300_000_000
MAX_BETA = 1.5
MIN_BETA = 0.5
# yfinance recommendationKey values, best to worst:
# 'strong_buy', 'buy', 'hold', 'underperform', 'sell'
ACCEPTABLE_RATINGS = {"strong_buy", "buy"}

# --- Additional stock-quality filters ---
# Minimum average daily share volume. Without this, a stock can pass every
# other filter and still be nearly impossible to buy/sell 100 shares of
# without moving the price yourself.
MIN_AVG_VOLUME = 100_000       # was 200,000 - still filters out genuinely
                                # illiquid names, less aggressively

# Exclude OTC/pink-sheet listings. Cheap price + small OTC exchange is a
# common combination for illiquid or troubled companies.
ACCEPTABLE_EXCHANGES = {"NMS", "NYQ", "NGM", "ASE", "NCM", "PCX"}
# NMS/NGM/NCM = Nasdaq tiers, NYQ = NYSE, ASE/PCX = NYSE American/Arca.
# yfinance returns these as the 'exchange' field in .info.

# --- Options-level filters ---
# You're not targeting a specific strike here - just checking that this
# stock's OPTIONS MARKET IN GENERAL is healthy enough to write calls on
# whenever you decide to, at whatever strike you pick later.
TARGET_DTE_DAYS = 60           # used only to pick a representative
                                # expiration to check liquidity on (~2
                                # months out) - not a hard requirement
DTE_TOLERANCE_DAYS = 30         # how far from that target an expiration
                                # can be and still get checked

# "ATM" = at-the-money = the strike closest to the current stock price.
# It's checked as a stand-in for "is this stock's options chain liquid",
# since the most-traded strike is usually the ATM one.
MAX_ATM_BID_ASK_SPREAD_PCT = 0.20  # ATM call's (ask-bid)/mid must be tighter
                                     # than this - a wide ATM spread means
                                     # the whole chain is probably illiquid
MIN_ATM_OPEN_INTEREST = 25          # contracts open on the ATM strike

# Sums open interest across EVERY call strike for the chosen expiration -
# a broader "is anyone trading this stock's options at all" signal, less
# sensitive to one thin strike than the ATM check alone.
MIN_TOTAL_CALL_OPEN_INTEREST = 200

RISK_FREE_RATE = 0.045         # rough approximation, update as needed

# =============================================================================


@dataclass
class Candidate:
    ticker: str
    price: float
    market_cap: float
    beta: float
    rating: str
    avg_volume: int
    exchange: str
    expiration_checked: str
    dte: int
    atm_strike: float
    atm_premium: float
    atm_bid_ask_spread_pct: float
    atm_open_interest: int
    atm_volume: int
    total_call_open_interest: int
    implied_vol: float
    est_atm_delta: float
    earnings_in_window: str
    notes: str


def bs_call_delta(spot, strike, days_to_exp, iv, r=RISK_FREE_RATE):
    """Estimate call delta from Black-Scholes, given IV from the option quote."""
    if iv is None or iv <= 0 or days_to_exp <= 0 or spot <= 0 or strike <= 0:
        return None
    t = days_to_exp / 365.0
    try:
        d1 = (math.log(spot / strike) + (r + 0.5 * iv ** 2) * t) / (iv * math.sqrt(t))
        return round(norm.cdf(d1), 3)
    except (ValueError, ZeroDivisionError):
        return None


def passes_stock_filters(info):
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    market_cap = info.get("marketCap")
    beta = info.get("beta")
    rating = info.get("recommendationKey")
    avg_volume = info.get("averageVolume") or info.get("averageDailyVolume10Day")
    exchange = info.get("exchange")

    if price is None or not (MIN_PRICE <= price <= MAX_PRICE):
        return False, None
    if market_cap is None or market_cap < MIN_MARKET_CAP:
        return False, None
    if beta is None or not (MIN_BETA <= beta <= MAX_BETA):
        return False, None
    if rating is None or rating.lower() not in ACCEPTABLE_RATINGS:
        return False, None
    if avg_volume is None or avg_volume < MIN_AVG_VOLUME:
        return False, None
    if exchange is None or exchange.upper() not in ACCEPTABLE_EXCHANGES:
        return False, None

    return True, {
        "price": price,
        "market_cap": market_cap,
        "beta": beta,
        "rating": rating,
        "avg_volume": avg_volume,
        "exchange": exchange,
    }


def pick_expiration(expirations, today):
    """Pick the expiration closest to TARGET_DTE_DAYS, within tolerance."""
    best = None
    best_diff = None
    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        diff = abs(dte - TARGET_DTE_DAYS)
        if diff <= DTE_TOLERANCE_DAYS and (best_diff is None or diff < best_diff):
            best, best_diff = (exp_str, dte), diff
    return best  # (expiration_str, dte) or None


def get_earnings_flag(tk, exp_date):
    """Check if an earnings date likely falls before expiration."""
    try:
        cal = tk.get_earnings_dates(limit=4)
        if cal is None or cal.empty:
            return "unknown"
        for idx in cal.index:
            edate = idx.date() if hasattr(idx, "date") else idx
            if date.today() <= edate <= exp_date:
                return f"YES ({edate})"
        return "no"
    except Exception:
        return "unknown"


def prefilter_by_price_volume(tickers):
    """Cheap bulk pass: keep only tickers whose recent price is inside
    [MIN_PRICE, MAX_PRICE] and whose average volume meets the minimum.
    If anything goes wrong, returns the list unchanged (nothing is lost)."""
    kept = []
    total = len(tickers)
    for i in range(0, total, PREFILTER_CHUNK_SIZE):
        chunk = tickers[i:i + PREFILTER_CHUNK_SIZE]
        print(f"  Pre-filtering {min(i + len(chunk), total)}/{total}...")
        try:
            data = yf.download(chunk, period="1mo", progress=False,
                               auto_adjust=True, threads=True)
            close = data["Close"]
            volume = data["Volume"]
            if len(chunk) == 1:  # single ticker comes back as a Series/flat frame
                close = close.to_frame(chunk[0]) if hasattr(close, "to_frame") else close
                volume = volume.to_frame(chunk[0]) if hasattr(volume, "to_frame") else volume
            last_price = close.ffill().iloc[-1]
            avg_vol = volume.mean()
            for t in chunk:
                try:
                    price, vol = last_price[t], avg_vol[t]
                except KeyError:
                    continue
                if pd.notna(price) and pd.notna(vol) \
                        and MIN_PRICE <= price <= MAX_PRICE and vol >= MIN_AVG_VOLUME:
                    kept.append(t)
        except Exception as e:
            print(f"  Pre-filter failed for one chunk ({e}); keeping it unfiltered.")
            kept.extend(chunk)
        time.sleep(1.0)
    return kept


def fetch_info_with_retry(tk):
    """Fetch tk.info, waiting and retrying if Yahoo rate limits us."""
    last_error = None
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            time.sleep(REQUEST_DELAY_SECONDS)
            return tk.info, None
        except Exception as e:
            last_error = e
            msg = str(e).lower()
            rate_limited = "rate" in msg or "too many" in msg or "429" in msg
            if rate_limited and attempt < RATE_LIMIT_RETRIES:
                time.sleep(RATE_LIMIT_WAIT_SECONDS * (attempt + 1))
                continue
            break
    return None, last_error


def screen_ticker(ticker, today):
    tk = yf.Ticker(ticker)
    info, err = fetch_info_with_retry(tk)
    if err is not None:
        return None, f"info fetch failed: {err}"

    ok, stock_data = passes_stock_filters(info)
    if not ok:
        return None, "failed stock filters"

    price = stock_data["price"]

    try:
        expirations = tk.options
    except Exception as e:
        return None, f"no options data: {e}"

    if not expirations:
        return None, "no options chain"

    picked = pick_expiration(expirations, today)
    if picked is None:
        return None, "no expiration near target DTE"
    exp_str, dte = picked
    exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()

    try:
        chain = tk.option_chain(exp_str)
        calls = chain.calls
    except Exception as e:
        return None, f"chain fetch failed: {e}"

    if calls.empty:
        return None, "no call strikes available"

    calls = calls.copy()
    calls["oi"] = calls["openInterest"].fillna(0)
    calls["vol"] = calls["volume"].fillna(0)
    total_call_oi = int(calls["oi"].sum())

    if total_call_oi < MIN_TOTAL_CALL_OPEN_INTEREST:
        return None, f"total call open interest too low ({total_call_oi})"

    # ATM = strike closest to current price - used as a stand-in for
    # "is this stock's options chain liquid in general"
    calls["dist_from_price"] = (calls["strike"] - price).abs()
    atm_row = calls.sort_values("dist_from_price").iloc[0]

    mid = (atm_row["bid"] + atm_row["ask"]) / 2
    if mid <= 0:
        return None, "no valid ATM bid/ask"

    spread_pct = (atm_row["ask"] - atm_row["bid"]) / mid
    atm_oi = int(atm_row["oi"])

    if atm_oi < MIN_ATM_OPEN_INTEREST:
        return None, f"ATM open interest too low ({atm_oi})"
    if spread_pct > MAX_ATM_BID_ASK_SPREAD_PCT:
        return None, f"ATM bid/ask spread too wide ({spread_pct:.0%})"

    strike = atm_row["strike"]
    iv = atm_row.get("impliedVolatility")
    delta = bs_call_delta(price, strike, dte, iv)
    earnings_flag = get_earnings_flag(tk, exp_date)

    candidate = Candidate(
        ticker=ticker,
        price=round(price, 2),
        market_cap=stock_data["market_cap"],
        beta=stock_data["beta"],
        rating=stock_data["rating"],
        avg_volume=int(stock_data["avg_volume"]),
        exchange=stock_data["exchange"],
        expiration_checked=exp_str,
        dte=dte,
        atm_strike=round(strike, 2),
        atm_premium=round(mid, 2),
        atm_bid_ask_spread_pct=round(spread_pct, 4),
        atm_open_interest=atm_oi,
        atm_volume=int(atm_row["vol"]),
        total_call_open_interest=total_call_oi,
        implied_vol=round(iv, 4) if iv else None,
        est_atm_delta=delta,
        earnings_in_window=earnings_flag,
        notes="",
    )
    return candidate, "ok"


def fetch_market_universe():
    """
    Pull every NYSE + Nasdaq-listed common stock from NASDAQ's public,
    free symbol directory (no API key, no login). Filters out test
    issues, ETFs, warrants, units, and preferred shares, since those
    aren't relevant to a buy-and-write-calls strategy.
    """
    if requests is None:
        sys.exit("AUTO_DISCOVER_UNIVERSE needs the 'requests' package: "
                  "py -m pip install requests")

    urls = {
        "nasdaq": "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
        "other": "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    }
    tickers = set()

    for name, url in urls.items():
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
        except Exception as e:
            print(f"  Warning: couldn't fetch {name} listing ({e}), skipping it.")
            continue

        # Both files are pipe-delimited; last line is a file-creation footer.
        lines = resp.text.strip().split("\n")
        df = pd.read_csv(StringIO("\n".join(lines[:-1])), sep="|")

        if name == "nasdaq":
            df = df[df["Test Issue"] == "N"]
            df = df[df["ETF"] == "N"]
            symbol_col = "Symbol"
        else:
            df = df[df["Test Issue"] == "N"]
            df = df[df["ETF"] == "N"]
            symbol_col = "ACT Symbol"

        for sym in df[symbol_col]:
            sym = str(sym).strip().upper()
            # Skip warrants/units/rights/preferred shares - these usually
            # contain a '.', '$', or trailing letter suffix like W/U/R,
            # and aren't relevant to a plain buy-and-write-calls strategy.
            if not sym or "." in sym or "$" in sym:
                continue
            if len(sym) >= 5 and sym[-1] in ("W", "U", "R"):
                continue
            tickers.add(sym)

    return sorted(tickers)


def load_tickers(path):
    """Load tickers from either a plain text file (one per line) or a
    Finviz-style CSV export (which has a 'Ticker' column)."""
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
        ticker_col = None
        for col in df.columns:
            if col.strip().lower() == "ticker":
                ticker_col = col
                break
        if ticker_col is None:
            sys.exit(
                f"{path} is a CSV but has no 'Ticker' column. "
                f"Columns found: {list(df.columns)}"
            )
        return [str(t).strip().upper() for t in df[ticker_col] if str(t).strip()]
    else:
        with open(path) as f:
            return [line.strip().upper() for line in f if line.strip()]


def main():
    if AUTO_DISCOVER_UNIVERSE:
        print("Fetching full NYSE/Nasdaq ticker list...")
        tickers = fetch_market_universe()
        random.shuffle(tickers)  # avoid always scanning the same A-names
        print(f"Found {len(tickers)} tickers. Capping at {MAX_TICKERS_TO_SCAN} "
              f"random tickers for this run (raise MAX_TICKERS_TO_SCAN in "
              f"CONFIG to scan more).")
        tickers = tickers[:MAX_TICKERS_TO_SCAN]
    else:
        try:
            tickers = load_tickers(TICKER_FILE)
        except FileNotFoundError:
            sys.exit(
                f"Couldn't find {TICKER_FILE}. Create it with one ticker per "
                f"line (e.g. from a Finviz export) and rerun."
            )

    if PREFILTER_BY_PRICE_VOLUME:
        print(f"Quick pre-filter on price/volume for {len(tickers)} tickers...")
        tickers = prefilter_by_price_volume(tickers)
        print(f"{len(tickers)} tickers passed the pre-filter.")
        if len(tickers) > MAX_FULL_CHECKS:
            tickers = tickers[:MAX_FULL_CHECKS]
        print(f"Running full checks on {len(tickers)} tickers.")

    today = date.today()
    results = []
    skipped = []
    done = 0

    with ThreadPoolExecutor(max_workers=SCAN_THREADS) as pool:
        futures = {pool.submit(screen_ticker, t, today): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            done += 1
            try:
                candidate, reason = future.result()
            except Exception as e:
                candidate, reason = None, f"unexpected error: {e}"
            print(f"[{done}/{len(tickers)}] {ticker}: {reason}")
            if candidate:
                results.append(candidate)
            else:
                skipped.append((ticker, reason))

    if results:
        df = pd.DataFrame([c.__dict__ for c in results])
        df = df.sort_values("total_call_open_interest", ascending=False)
        # Show results on screen first, so nothing is lost if saving fails
        show_cols = ["ticker", "price", "beta", "rating", "atm_bid_ask_spread_pct",
                     "total_call_open_interest", "earnings_in_window"]
        print("\nCandidates:")
        print(df[show_cols].to_string(index=False))

        try:
            df.to_csv(OUTPUT_FILE, index=False)
            print(f"\n{len(results)} candidates written to {OUTPUT_FILE}")
        except PermissionError:
            # Usually means the CSV is open in Excel - save under a new name
            alt = OUTPUT_FILE.replace(
                ".csv", f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            df.to_csv(alt, index=False)
            print(f"\n'{OUTPUT_FILE}' is locked (open in Excel?). "
                  f"Saved {len(results)} candidates to {alt} instead.")
    else:
        print("\nNo candidates passed all filters.")

    if skipped:
        print(f"\n{len(skipped)} tickers skipped (see reasons above).")


if __name__ == "__main__":
    main()
