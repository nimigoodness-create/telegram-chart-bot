"""
Telegram bot for market chart analysis and trading signals.
"""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime, timezone
from io import BytesIO

from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, InputFile, InputMediaPhoto, Update
from telegram.constants import ParseMode, ChatAction
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from analysis import (
    DEFAULT_TIMEFRAME,
    STRATEGIES,
    TIMEFRAMES,
    SignalResult,
    analyze,
    fmt_price,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# httpx logs request URLs at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

HELP_TEXT = """
📈 *Market Chart Analyzer Bot*

I analyze stocks, crypto, forex, gold and indices with three strategies and give *BUY / SELL / WAIT* signals with stop loss and take profit.

*Commands:*
/start — Welcome message
/help — Show this help
/analyze <symbol> [timeframe] — Full analysis + chart
/signal <symbol> [timeframe] — Quick signal only
/chart <symbol> [timeframe] — Chart with levels

*Timeframes:* M1, M5, M15, M30, H1, H4, D1 (default), W1, MN
You can also tap the buttons under a chart to switch.

*Examples:*
`/analyze AAPL`
`/analyze BTC-USD H1`
`/analyze ETH-USD M15`
`/analyze TSLA`
`/analyze XAUUSD M15`
`/analyze EURUSD`
`/analyze ^GSPC`  (S&P 500)

*Strategy tabs under each reply:*
• CRT: a candle sweeps the previous range and closes back inside
• SLP: market structure, liquidity and the order block (point of interest)
• ICT: liquidity sweep, structure shift and fair value gap

*Match your MT5 chart:*
Add the price you see right now, e.g. `XAUUSD M15 3524.10`
All levels shift to fit it, and the buttons keep it. Send it again to update, or `XAUUSD reset` to stop.

*Tips:*
• Every request downloads new data; tap 🔄 Refresh to update a reply
• Gold is `XAUUSD`; prices can differ a little from your broker
• You can also just send a symbol as a message, e.g. `AAPL` or `btc-usd h4`
• Signals are educational only — not financial advice
"""


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "👋 Welcome to the *Market Chart Analyzer*!\n\n"
        "Send me a ticker like `AAPL`, `BTC-USD` or use /analyze SYMBOL.\n\n"
        "Type /help for full commands.",
        parse_mode=ParseMode.MARKDOWN,
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT, parse_mode=ParseMode.MARKDOWN)


def parse_request(words: list[str]) -> tuple[str, str, float | str | None] | None:
    """Turn ["xauusd", "m15", "3524.10"] into (symbol, timeframe, price).

    The timeframe and price are optional. "reset" in place of a price forgets
    the saved one.
    """
    if not words:
        return None
    symbol, rest = words[0].upper().lstrip("$"), words[1:]
    timeframe = DEFAULT_TIMEFRAME
    if rest and rest[0].upper() in TIMEFRAMES:
        timeframe = rest.pop(0).upper()
    if not rest:
        return symbol, timeframe, None
    if len(rest) > 1:
        return None
    if rest[0].lower() == "reset":
        return symbol, timeframe, "reset"
    try:
        price = float(rest[0].replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(price) or price <= 0:
        return None
    return symbol, timeframe, price


def chart_keyboard(symbol: str, current: str, quick: bool, strategy: str) -> InlineKeyboardMarkup:
    kind = "s" if quick else "c"

    def button(label: str, timeframe: str, name: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(label, callback_data=f"{kind}|{timeframe}|{name}|{symbol}")

    tabs = [button(f"• {name} •" if name == strategy else name, current, name) for name in STRATEGIES]
    buttons = [button(f"• {tf} •" if tf == current else tf, tf, strategy) for tf in TIMEFRAMES]
    # Same request as the one shown, so it redraws from fresh data.
    refresh = button("🔄 Refresh", current, strategy)
    return InlineKeyboardMarkup([tabs, buttons[:5], buttons[5:], [refresh]])


def describe_zone(result: SignalResult) -> str:
    """The body of an SLP or ICT reply."""
    d, buy = result.details, result.signal == "BUY"
    low, high = d["zone"]
    zone = f"`{fmt_price(low)}` – `{fmt_price(high)}`"
    if result.strategy == "SLP":
        why = f"Structure is {'bullish' if buy else 'bearish'}: price broke `{fmt_price(d['broken'])}`."
        if d["swept"] is not None:
            why += f" Liquidity at `{fmt_price(d['swept'])}` was swept first."
    else:
        why = (
            f"Liquidity at `{fmt_price(d['swept'])}` was swept, then structure shifted "
            f"past `{fmt_price(d['broken'])}`."
        )
    state = {
        "pending": f"⏳ Pending: wait for price to come back {'down' if buy else 'up'} to the zone.",
        "in zone": "🎯 Price is in the entry zone now.",
        "through zone": "⚠️ Price has pushed through the zone toward the stop. Wait, don't enter yet.",
        "left zone": "⚠️ Entry already triggered and price left the zone. Don't chase it.",
    }[d["status"]]
    return (
        f"{why}\n{state}\n"
        f"{d['zone_name']} (entry): {zone}\n"
        f"Stop loss: `{fmt_price(d['stop'])}`\n"
        f"TP1: `{fmt_price(d['tp1'])}`{' — already reached' if d['tp1_reached'] else ''}\n"
        f"TP2: `{fmt_price(d['tp2'])}`"
    )


def format_result(result: SignalResult, quick: bool, matched_at: str | None = None) -> str:
    emoji = {"BUY": "🟢", "SELL": "🔴", "WAIT": "🟡"}[result.signal]
    d = result.details
    text = (
        f"{emoji} *{result.symbol}*  `{fmt_price(result.price)}` ({result.change_pct:+.2f}%)\n"
        f"*{result.strategy} signal: {result.signal}* · {result.timeframe}\n"
        f"_Data: {result.as_of}_\n"
    )
    if matched_at:
        decimals = 5 if abs(result.price) < 10 else 2
        text += f"_Matched to your price ({result.offset:+.{decimals}f}), set {matched_at}_\n"
    text += "\n"
    if result.signal == "WAIT" and result.strategy != "CRT":
        text += (
            f"No live {result.strategy} setup. Watch this liquidity:\n"
            f"Above `{fmt_price(d['range_high'])}`\n"
            f"Below `{fmt_price(d['range_low'])}`"
        )
    elif result.signal == "WAIT":
        text += (
            "No live setup. Watch this range:\n"
            f"High `{fmt_price(d['range_high'])}` — sweep and close back inside = SELL\n"
            f"Low `{fmt_price(d['range_low'])}` — sweep and close back inside = BUY"
        )
    elif result.strategy != "CRT":
        text += describe_zone(result)
    else:
        swept = "low" if result.signal == "BUY" else "high"
        text += (
            f"The range {swept} was swept and the candle closed back inside.\n"
            f"Stop loss: `{fmt_price(d['stop'])}`\n"
            f"TP1 (mid range): `{fmt_price(d['tp1'])}`{' — already reached' if d['tp1_reached'] else ''}\n"
            f"TP2: `{fmt_price(d['tp2'])}`"
        )
    if not quick:
        text += "\n\n_⚠️ Educational only — not financial advice._"
    return text


async def _run_analysis(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    symbol: str,
    timeframe: str,
    quick: bool = False,
    price: float | str | None = None,
    strategy: str = "CRT",
) -> None:
    """Reply with an analysis, or update the message in place after a button tap."""
    query = update.callback_query
    message = update.effective_message
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    # Price matches are remembered per user and symbol until the bot restarts.
    matches = context.user_data.setdefault("matches", {})
    if price == "reset":
        matches.pop(symbol, None)
        price = None
    offset, matched_at = matches.get(symbol, (0.0, None))

    try:
        result = analyze(
            symbol, timeframe, include_chart=not quick, my_price=price, offset=offset, strategy=strategy
        )
    except ValueError as e:
        await message.reply_text(f"❌ {e}")
        return
    except Exception as e:
        logger.exception("Analysis failed for %s %s", symbol, timeframe)
        await message.reply_text(
            f"❌ Analysis failed for `{symbol}`.\nError: `{type(e).__name__}: {e}`\n\n"
            "Make sure the symbol is valid on Yahoo Finance (e.g. AAPL, BTC-USD, EURUSD=X).",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    if price is not None:
        matched_at = datetime.now(timezone.utc).strftime("%d %b %H:%M UTC")
        matches[result.symbol] = (result.offset, matched_at)

    text = format_result(result, quick, matched_at)
    keyboard = chart_keyboard(result.symbol, timeframe, quick, strategy)
    options = {"parse_mode": ParseMode.MARKDOWN, "reply_markup": keyboard}
    photo = None
    if result.chart_bytes:
        photo = InputFile(BytesIO(result.chart_bytes), filename=f"{result.symbol}_chart.png")

    try:
        if query and photo and message.photo:
            media = InputMediaPhoto(result.chart_bytes, caption=text, parse_mode=ParseMode.MARKDOWN)
            await query.edit_message_media(media=media, reply_markup=keyboard)
        elif query and not photo and message.text:
            await query.edit_message_text(text, **options)
        elif photo:
            await message.reply_photo(photo=photo, caption=text, **options)
        else:
            await message.reply_text(text, **options)
    except BadRequest as e:
        # Tapping the timeframe already shown changes nothing.
        if "not modified" not in str(e).lower():
            raise


async def _command(update: Update, context: ContextTypes.DEFAULT_TYPE, name: str, quick: bool) -> None:
    request = parse_request(context.args or [])
    if not request:
        await update.message.reply_text(
            f"Usage: `/{name} SYMBOL [TIMEFRAME] [YOUR PRICE]`\nExample: `/{name} XAUUSD M15 3524.10`\n"
            f"Timeframes: {', '.join(TIMEFRAMES)}",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    symbol, timeframe, price = request
    await _run_analysis(update, context, symbol, timeframe, quick=quick, price=price)


async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _command(update, context, "analyze", quick=False)


async def signal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _command(update, context, "signal", quick=True)


async def chart_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _command(update, context, "chart", quick=False)


async def timeframe_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    kind, timeframe, *rest = query.data.split("|")
    # Buttons sent before the strategy tabs existed carry no strategy.
    strategy, symbol = rest if len(rest) == 2 else ("CRT", rest[0])
    if timeframe in TIMEFRAMES and strategy in STRATEGIES:
        await _run_analysis(update, context, symbol, timeframe, quick=kind == "s", strategy=strategy)


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text or text.startswith("/"):
        return
    request = parse_request(text.split())
    if not request or len(request[0]) > 20:
        await update.message.reply_text(
            "Send a ticker symbol, with an optional timeframe and your price (e.g. `AAPL`, `XAUUSD M15 3524.10`), or use /help.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    symbol, timeframe, price = request
    await _run_analysis(update, context, symbol, timeframe, price=price)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error("Exception while handling an update:", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text(
            "⚠️ Something went wrong. Please try again later."
        )


def main() -> None:
    if not TOKEN:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN not set.\n"
            "Add it in Railway Variables."
        )

    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("analyze", analyze_cmd))
    app.add_handler(CommandHandler("signal", signal_cmd))
    app.add_handler(CommandHandler("chart", chart_cmd))
    app.add_handler(CallbackQueryHandler(timeframe_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler))
    app.add_error_handler(error_handler)

    logger.info("Bot starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
