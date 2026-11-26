import os
import time
import threading
import queue
from datetime import datetime, timezone

import requests
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk

# ============================================================
# TAURAS QUANT LAB - DESKTOP BITCOIN RESEARCH TERMINAL
# Based on the user's uploaded multi-factor strategy.
# Signal generation only. No order execution.
# ============================================================

SYMBOL = "BTCUSDT"
TIMEFRAME = "15m"
API = "https://data-api.binance.vision"

REFRESH_SECONDS = 5
PROFILE_BINS = 40
VALUE_AREA = 0.70
ATR_MULTIPLIER = 1.5
RISK_REWARD = 2.0
BUY_THRESHOLD = 4
SELL_THRESHOLD = -4

BG = "#0b1220"
PANEL = "#111c2e"
PANEL2 = "#17243a"
BORDER = "#26364f"
TEXT = "#e6edf7"
MUTED = "#91a2ba"
GREEN = "#21c783"
RED = "#f05b68"
YELLOW = "#f4bd50"
BLUE = "#56a6ff"
PURPLE = "#b69cff"


# ------------------------- MARKET DATA -------------------------

def get_price():
    response = requests.get(
        API + "/api/v3/ticker/price",
        params={"symbol": SYMBOL},
        timeout=10
    )
    response.raise_for_status()
    return float(response.json()["price"])


def get_candles():
    response = requests.get(
        API + "/api/v3/klines",
        params={"symbol": SYMBOL, "interval": TIMEFRAME, "limit": 300},
        timeout=15
    )
    response.raise_for_status()

    columns = [
        "time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_volume", "taker_buy_quote", "ignore"
    ]
    df = pd.DataFrame(response.json(), columns=columns)

    for col in [
        "open", "high", "low", "close", "volume",
        "taker_buy_volume"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["close_time"] = pd.to_numeric(df["close_time"], errors="coerce")
    df = df.dropna(subset=["time", "open", "high", "low", "close", "volume"])

    # Keep completed candles only.
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].copy()
    return df.reset_index(drop=True)


# ------------------------- INDICATORS -------------------------

def calculate_indicators(df):
    df = df.copy()

    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100

    previous_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["typical"] = (df["high"] + df["low"] + df["close"]) / 3
    return df


# ------------------------- VOLUME PROFILE -------------------------

def calculate_volume_profile(df):
    if len(df) < 2:
        return None

    prices = df["typical"].to_numpy(dtype=float)
    volumes = df["volume"].to_numpy(dtype=float)

    low = float(df["low"].min())
    high = float(df["high"].max())
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return None

    histogram, edges = np.histogram(
        prices,
        bins=PROFILE_BINS,
        range=(low, high),
        weights=volumes
    )

    total_volume = float(histogram.sum())
    if total_volume <= 0:
        return None

    poc_index = int(np.argmax(histogram))
    target_volume = total_volume * VALUE_AREA
    left = right = poc_index
    accumulated = float(histogram[poc_index])

    while accumulated < target_volume:
        left_volume = histogram[left - 1] if left > 0 else -1
        right_volume = histogram[right + 1] if right < len(histogram) - 1 else -1

        if left_volume < 0 and right_volume < 0:
            break

        if right_volume > left_volume:
            right += 1
            accumulated += float(histogram[right])
        else:
            left -= 1
            accumulated += float(histogram[left])

    poc = (edges[poc_index] + edges[poc_index + 1]) / 2
    return {
        "POC": float(poc),
        "VAH": float(edges[right + 1]),
        "VAL": float(edges[left]),
        "TOTAL_VOLUME": total_volume,
        "histogram": histogram,
        "edges": edges
    }


def calculate_session_vwap(df):
    times = pd.to_datetime(df["time"], unit="ms", utc=True)
    current_day = times.iloc[-1].date()
    session = df[times.dt.date == current_day]

    volume = float(session["volume"].sum())
    if volume <= 0:
        return np.nan

    return float((session["typical"] * session["volume"]).sum() / volume)


def calculate_order_flow(df):
    recent = df.tail(8)
    buy_volume = float(recent["taker_buy_volume"].sum())
    sell_volume = float(recent["volume"].sum() - buy_volume)
    total = buy_volume + sell_volume

    if total <= 0:
        return 0.0

    return (buy_volume - sell_volume) / total


def detect_fvg(df):
    if len(df) < 3:
        return "NONE"

    first = df.iloc[-3]
    latest = df.iloc[-1]

    if latest["low"] > first["high"]:
        return "BULLISH"
    if latest["high"] < first["low"]:
        return "BEARISH"
    return "NONE"


# ------------------------- QUANT STRATEGY -------------------------

def analyze_market(df):
    if len(df) < 60:
        return None

    candle = df.iloc[-1]
    price = float(candle["close"])

    vwap = calculate_session_vwap(df)
    session_vp = calculate_volume_profile(df.tail(96))
    frvp = calculate_volume_profile(df.tail(48))
    order_flow = calculate_order_flow(df)
    fvg = detect_fvg(df)

    if session_vp is None or frvp is None or not np.isfinite(vwap):
        return None

    score = 0
    reasons = []

    if price > vwap:
        score += 1
        reasons.append(("Above VWAP", "BUY"))
    elif price < vwap:
        score -= 1
        reasons.append(("Below VWAP", "SELL"))

    if price > session_vp["POC"]:
        score += 1
        reasons.append(("Above Session POC", "BUY"))
    elif price < session_vp["POC"]:
        score -= 1
        reasons.append(("Below Session POC", "SELL"))

    if price > session_vp["VAH"]:
        score += 2
        reasons.append(("Above VAH", "BUY"))
    elif price < session_vp["VAL"]:
        score -= 2
        reasons.append(("Below VAL", "SELL"))

    if order_flow > 0.05:
        score += 1
        reasons.append(("Positive Order Flow Proxy", "BUY"))
    elif order_flow < -0.05:
        score -= 1
        reasons.append(("Negative Order Flow Proxy", "SELL"))

    if fvg == "BULLISH":
        score += 1
        reasons.append(("Bullish FVG", "BUY"))
    elif fvg == "BEARISH":
        score -= 1
        reasons.append(("Bearish FVG", "SELL"))

    if candle["EMA20"] > candle["EMA50"]:
        score += 1
        reasons.append(("Bullish EMA Trend", "BUY"))
    elif candle["EMA20"] < candle["EMA50"]:
        score -= 1
        reasons.append(("Bearish EMA Trend", "SELL"))

    if candle["RSI"] > 70:
        score -= 1
        reasons.append(("RSI Overbought", "SELL"))
    elif candle["RSI"] < 30:
        score += 1
        reasons.append(("RSI Oversold", "BUY"))

    if score >= BUY_THRESHOLD:
        signal = "BUY"
    elif score <= SELL_THRESHOLD:
        signal = "SELL"
    else:
        signal = "WAIT"

    atr = float(candle["ATR"])
    if not np.isfinite(atr) or atr <= 0:
        return None

    entry = price
    if signal == "BUY":
        sl = entry - ATR_MULTIPLIER * atr
        tp = entry + (entry - sl) * RISK_REWARD
    elif signal == "SELL":
        sl = entry + ATR_MULTIPLIER * atr
        tp = entry - (sl - entry) * RISK_REWARD
    else:
        sl = tp = None

    return {
        "signal": signal,
        "score": int(score),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "vwap": float(vwap),
        "session_vp": session_vp,
        "frvp": frvp,
        "order_flow": float(order_flow),
        "fvg": fvg,
        "rsi": float(candle["RSI"]),
        "atr": atr,
        "ema20": float(candle["EMA20"]),
        "ema50": float(candle["EMA50"]),
        "candle_time": int(candle["time"]),
        "reasons": reasons
    }


# ------------------------- CUSTOM CANVAS CHART -------------------------

class PriceChart(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(
            parent, bg=PANEL, highlightthickness=0,
            **kwargs
        )
        self.df = None
        self.result = None
        self.bind("<Configure>", lambda event: self.draw())

    def set_data(self, df, result):
        self.df = df
        self.result = result
        self.draw()

    def draw(self):
        self.delete("all")
        width = max(self.winfo_width(), 500)
        height = max(self.winfo_height(), 300)

        self.create_text(
            18, 16, anchor="nw", text="BTCUSDT  |  15 MIN CANDLES",
            fill=TEXT, font=("Segoe UI", 11, "bold")
        )

        if self.df is None or len(self.df) < 5:
            self.create_text(
                width / 2, height / 2, text="Waiting for market data...",
                fill=MUTED, font=("Segoe UI", 13)
            )
            return

        data = self.df.tail(65).reset_index(drop=True)
        low = float(data["low"].min())
        high = float(data["high"].max())

        if self.result:
            for key in ("vwap",):
                value = self.result.get(key)
                if value is not None and np.isfinite(value):
                    low = min(low, float(value))
                    high = max(high, float(value))
            vp = self.result.get("session_vp") or {}
            for key in ("POC", "VAH", "VAL"):
                value = vp.get(key)
                if value is not None:
                    low = min(low, float(value))
                    high = max(high, float(value))

        span = max(high - low, 1.0)
        low -= span * 0.08
        high += span * 0.08

        left = 65
        right = width - 105
        top = 48
        bottom = height - 35
        plot_w = right - left
        plot_h = bottom - top

        def y(value):
            return bottom - ((float(value) - low) / (high - low)) * plot_h

        # Horizontal grid and price labels.
        for i in range(6):
            yy = top + i * plot_h / 5
            price = high - i * (high - low) / 5
            self.create_line(left, yy, right, yy, fill=BORDER, dash=(2, 4))
            self.create_text(
                right + 8, yy, anchor="w",
                text=f"{price:,.0f}", fill=MUTED,
                font=("Segoe UI", 8)
            )

        # Candlesticks.
        step = plot_w / max(len(data), 1)
        body_w = max(3, min(10, step * 0.62))

        for i, row in data.iterrows():
            x = left + (i + 0.5) * step
            yo = y(row["open"])
            yc = y(row["close"])
            yh = y(row["high"])
            yl = y(row["low"])
            color = GREEN if row["close"] >= row["open"] else RED

            self.create_line(x, yh, x, yl, fill=color, width=1)
            self.create_rectangle(
                x - body_w / 2, min(yo, yc),
                x + body_w / 2, max(yo, yc) if abs(yo-yc) > 1 else min(yo, yc)+1.5,
                fill=color, outline=color
            )

        # Quantitative reference levels.
        if self.result:
            levels = [
                ("VWAP", self.result.get("vwap"), BLUE),
                ("POC", self.result["session_vp"].get("POC"), PURPLE),
                ("VAH", self.result["session_vp"].get("VAH"), YELLOW),
                ("VAL", self.result["session_vp"].get("VAL"), YELLOW),
            ]
            for label, value, color in levels:
                if value is None:
                    continue
                yy = y(value)
                self.create_line(left, yy, right, yy, fill=color, dash=(7, 4), width=1)
                self.create_text(
                    left + 5, yy - 9, anchor="w",
                    text=f"{label} {value:,.1f}",
                    fill=color, font=("Segoe UI", 8, "bold")
                )

        self.create_text(
            left, height - 17, anchor="w",
            text="Older candles", fill=MUTED, font=("Segoe UI", 8)
        )
        self.create_text(
            right, height - 17, anchor="e",
            text="Latest completed candle", fill=MUTED,
            font=("Segoe UI", 8)
        )


# ------------------------- DESKTOP APPLICATION -------------------------

class TaurasApp:
    def __init__(self, root):
        self.root = root
        self.root.title("TAURAS QUANT LAB | Bitcoin Quantitative Terminal")
        self.root.geometry("1420x900")
        self.root.minsize(1100, 720)
        self.root.configure(bg=BG)

        self.events = queue.Queue()
        self.running = True
        self.latest_df = None
        self.latest_result = None
        self.latest_price = None
        self.last_candle_time = None

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(250, self.process_events)

        worker = threading.Thread(target=self.market_worker, daemon=True)
        worker.start()

    def make_label(self, parent, text, size=10, color=TEXT, bold=False, **kwargs):
        return tk.Label(
            parent, text=text, bg=parent.cget("bg"), fg=color,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            **kwargs
        )

    def build_ui(self):
        # Header
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=18, pady=(14, 10))

        title_box = tk.Frame(header, bg=BG)
        title_box.pack(side="left")

        self.make_label(
            title_box, "TAURAS QUANT LAB", 21, TEXT, True
        ).pack(anchor="w")
        self.make_label(
            title_box, "QUANTITATIVE RESEARCH  •  DIGITAL ASSETS", 9, MUTED, True
        ).pack(anchor="w", pady=(2, 0))

        status_box = tk.Frame(header, bg=BG)
        status_box.pack(side="right")
        self.status_label = self.make_label(
            status_box, "● CONNECTING TO MARKET DATA", 10, YELLOW, True
        )
        self.status_label.pack(anchor="e")
        self.time_label = self.make_label(
            status_box, "Waiting for first update...", 9, MUTED
        )
        self.time_label.pack(anchor="e", pady=(4, 0))

        # Market strip
        strip = tk.Frame(self.root, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        strip.pack(fill="x", padx=18, pady=(0, 12))

        self.price_label = tk.Label(
            strip, text="BTCUSDT  $ --",
            bg=PANEL, fg=TEXT, font=("Segoe UI", 22, "bold"),
            padx=18, pady=12
        )
        self.price_label.pack(side="left")

        self.change_label = tk.Label(
            strip, text="LIVE MARKET PRICE",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold"),
            padx=12
        )
        self.change_label.pack(side="left")

        self.market_meta = tk.Label(
            strip, text="TIMEFRAME  15m    |    DATA  BINANCE PUBLIC API",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 9),
            padx=18
        )
        self.market_meta.pack(side="right")

        # Main content
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=18, pady=(0, 12))

        left = tk.Frame(main, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))

        right = tk.Frame(main, bg=BG, width=330)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        # Chart panel
        chart_panel = tk.Frame(
            left, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        chart_panel.pack(fill="both", expand=True)

        chart_header = tk.Frame(chart_panel, bg=PANEL)
        chart_header.pack(fill="x", padx=14, pady=(10, 0))
        self.make_label(
            chart_header, "PRICE STRUCTURE & QUANT LEVELS", 10, TEXT, True
        ).pack(side="left")
        self.make_label(
            chart_header, "EMA context  •  VWAP  •  Volume Profile", 8, MUTED
        ).pack(side="right")

        self.chart = PriceChart(chart_panel)
        self.chart.pack(fill="both", expand=True, padx=8, pady=8)

        # Signal card
        signal_card = tk.Frame(
            right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        signal_card.pack(fill="x", pady=(0, 10))

        self.make_label(signal_card, "QUANT SIGNAL", 10, MUTED, True).pack(
            anchor="w", padx=14, pady=(12, 4)
        )

        self.signal_label = tk.Label(
            signal_card, text="WAIT",
            bg=PANEL2, fg=YELLOW, font=("Segoe UI", 25, "bold"),
            padx=10, pady=12
        )
        self.signal_label.pack(fill="x", padx=12, pady=4)

        self.score_label = self.make_label(
            signal_card, "CONFLUENCE SCORE   --", 10, TEXT, True
        )
        self.score_label.pack(anchor="w", padx=14, pady=(8, 2))

        self.entry_label = self.make_label(signal_card, "Entry       --", 9, MUTED)
        self.entry_label.pack(anchor="w", padx=14, pady=3)
        self.sl_label = self.make_label(signal_card, "Stop Loss   --", 9, MUTED)
        self.sl_label.pack(anchor="w", padx=14, pady=3)
        self.tp_label = self.make_label(signal_card, "Take Profit --", 9, MUTED)
        self.tp_label.pack(anchor="w", padx=14, pady=(3, 12))

        # Levels card
        levels = tk.Frame(
            right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        levels.pack(fill="x", pady=(0, 10))
        self.make_label(levels, "VOLUME PROFILE LEVELS", 10, TEXT, True).pack(
            anchor="w", padx=14, pady=(12, 8)
        )

        self.poc_label = self.make_label(levels, "POC     --", 10, PURPLE, True)
        self.poc_label.pack(anchor="w", padx=14, pady=4)
        self.vah_label = self.make_label(levels, "VAH     --", 10, YELLOW, True)
        self.vah_label.pack(anchor="w", padx=14, pady=4)
        self.val_label = self.make_label(levels, "VAL     --", 10, YELLOW, True)
        self.val_label.pack(anchor="w", padx=14, pady=4)
        self.vwap_label = self.make_label(levels, "VWAP    --", 10, BLUE, True)
        self.vwap_label.pack(anchor="w", padx=14, pady=(4, 12))

        # Metrics card
        metrics = tk.Frame(
            right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        metrics.pack(fill="x", pady=(0, 10))
        self.make_label(metrics, "MARKET METRICS", 10, TEXT, True).pack(
            anchor="w", padx=14, pady=(12, 8)
        )

        self.rsi_label = self.make_label(metrics, "RSI 14       --", 9, TEXT)
        self.rsi_label.pack(anchor="w", padx=14, pady=3)
        self.atr_label = self.make_label(metrics, "ATR 14       --", 9, TEXT)
        self.atr_label.pack(anchor="w", padx=14, pady=3)
        self.flow_label = self.make_label(metrics, "ORDER FLOW  --", 9, TEXT)
        self.flow_label.pack(anchor="w", padx=14, pady=3)
        self.fvg_label = self.make_label(metrics, "FVG          --", 9, TEXT)
        self.fvg_label.pack(anchor="w", padx=14, pady=3)
        self.ema_label = self.make_label(metrics, "EMA TREND    --", 9, TEXT)
        self.ema_label.pack(anchor="w", padx=14, pady=(3, 12))

        # Confirmation card
        confirm = tk.Frame(
            right, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        confirm.pack(fill="both", expand=True)
        self.make_label(confirm, "STRATEGY CONFIRMATIONS", 10, TEXT, True).pack(
            anchor="w", padx=14, pady=(12, 7)
        )

        self.confirm_text = tk.Text(
            confirm, height=9, bg=PANEL, fg=MUTED,
            insertbackground=TEXT, relief="flat",
            font=("Segoe UI", 9), wrap="word",
            padx=12, pady=5, state="disabled"
        )
        self.confirm_text.pack(fill="both", expand=True, padx=4, pady=(0, 8))

        # Footer
        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=18, pady=(0, 12))
        self.make_label(
            footer,
            "RESEARCH MODE  •  SIGNALS ONLY  •  AUTO EXECUTION DISABLED",
            9, MUTED, True
        ).pack(side="left")
        self.make_label(
            footer, "Profile is candle-volume approximation; not tick-level footprint data.",
            8, MUTED
        ).pack(side="right")

    def market_worker(self):
        while self.running:
            try:
                price = get_price()
                df = get_candles()

                if len(df) < 60:
                    raise ValueError("Not enough completed candles received")

                df = calculate_indicators(df)
                candle_time = int(df.iloc[-1]["time"])

                # Signal is recalculated only for a new completed candle.
                if candle_time != self.last_candle_time:
                    result = analyze_market(df)
                    self.last_candle_time = candle_time
                else:
                    result = self.latest_result

                self.events.put({
                    "ok": True,
                    "price": price,
                    "df": df,
                    "result": result
                })

            except Exception as exc:
                self.events.put({"ok": False, "error": str(exc)})

            time.sleep(REFRESH_SECONDS)

    def process_events(self):
        try:
            while True:
                event = self.events.get_nowait()

                if not event["ok"]:
                    self.status_label.config(
                        text="● DATA CONNECTION ISSUE",
                        fg=RED
                    )
                    self.time_label.config(text=event["error"][:100])
                    continue

                self.latest_price = event["price"]
                self.latest_df = event["df"]
                self.latest_result = event["result"]
                self.update_dashboard()

        except queue.Empty:
            pass

        if self.running:
            self.root.after(250, self.process_events)

    def update_dashboard(self):
        price = self.latest_price
        result = self.latest_result
        df = self.latest_df

        self.price_label.config(text=f"BTCUSDT   ${price:,.2f}")
        self.status_label.config(text="● MARKET DATA CONNECTED", fg=GREEN)
        self.time_label.config(
            text="Last refresh: " + datetime.now().strftime("%H:%M:%S")
        )

        self.chart.set_data(df, result)

        if result is None:
            self.signal_label.config(text="WAIT", fg=YELLOW)
            return

        signal = result["signal"]
        color = GREEN if signal == "BUY" else RED if signal == "SELL" else YELLOW

        self.signal_label.config(text=signal, fg=color)
        self.score_label.config(text=f"CONFLUENCE SCORE   {result['score']:+d}")

        self.entry_label.config(
            text=f"Entry       {self.money(result['entry'])}"
        )
        self.sl_label.config(
            text=f"Stop Loss   {self.money(result['sl'])}"
        )
        self.tp_label.config(
            text=f"Take Profit {self.money(result['tp'])}"
        )

        vp = result["session_vp"]
        self.poc_label.config(text=f"POC     {self.money(vp['POC'])}")
        self.vah_label.config(text=f"VAH     {self.money(vp['VAH'])}")
        self.val_label.config(text=f"VAL     {self.money(vp['VAL'])}")
        self.vwap_label.config(text=f"VWAP    {self.money(result['vwap'])}")

        self.rsi_label.config(text=f"RSI 14       {result['rsi']:.2f}")
        self.atr_label.config(text=f"ATR 14       {result['atr']:.2f}")
        self.flow_label.config(
            text=f"ORDER FLOW  {result['order_flow']:+.3f}"
        )
        self.fvg_label.config(text=f"FVG          {result['fvg']}")
        trend = "BULLISH" if result["ema20"] > result["ema50"] else (
            "BEARISH" if result["ema20"] < result["ema50"] else "NEUTRAL"
        )
        self.ema_label.config(text=f"EMA TREND    {trend}")

        self.confirm_text.config(state="normal")
        self.confirm_text.delete("1.0", "end")

        if result["reasons"]:
            for reason, direction in result["reasons"]:
                tag = "buy" if direction == "BUY" else "sell"
                self.confirm_text.insert("end", "• " + reason + "\n", tag)
        else:
            self.confirm_text.insert("end", "No directional confirmations.\n")

        self.confirm_text.tag_config("buy", foreground=GREEN)
        self.confirm_text.tag_config("sell", foreground=RED)
        self.confirm_text.config(state="disabled")

    @staticmethod
    def money(value):
        return "--" if value is None else f"${value:,.2f}"

    def close(self):
        self.running = False
        self.root.destroy()


def main():
    root = tk.Tk()
    TaurasApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
