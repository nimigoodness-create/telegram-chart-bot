"""
Telegram bot for market chart analysis and trading signals.
"""

from __future__ import annotations

import logging
import os
from io import BytesIO

from dotenv import load_dotenv
from telegram import Update, InputFile
from telegram.constants import ParseMode, ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from analysis import analyze, SignalResult

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# httpx logs request URLs at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

DEFAULT_PERIOD = "3mo"
DEFAULT_INTERVAL = "1d"

HELP_TEXT = """
📈 *Market Chart Analyzer Bot*

I analyze stocks, crypto, forex and indices using technical indicators (RSI, MACD, Moving Averages, Bollinger Bands) and give *BUY / SELL / HOLD* signals.

*Commands:*
/start — Welcome message
/help — Show this help
/analyze <symbol> — Full analysis + chart
/signal <symbol> — Quick signal only
/chart <symbol> — Chart with indicators

*Examples:*
`/analyze AAPL`
`/analyze BTC-USD`
`/analyze ETH-USD`
`/analyze TSLA`
`/analyze EURUSD=X`
`/analyze ^GSPC`  (S&P 500)

*Tips:*
• Use Yahoo Finance symbols (BTC-USD, AAPL, etc.)
• You can also just send a symbol as a message, e.g. `AAPL` or `btc-usd`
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


async def _run_analysis(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    symbol: str,
    with_chart: bool = True,
    quick: bool = False,
) -> None:
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

    try:
        result: SignalResult = analyze(
            symbol,
            period=DEFAULT_PERIOD,
            interval=DEFAULT_INTERVAL,
            include_chart=with_chart,
        )
    except ValueError as e:
        await update.message.reply_text(f"❌ {e}")
        return
    except Exception as e:
        logger.exception("Analysis failed for %s", symbol)
        await update.message.reply_text(
            f"❌ Analysis failed for `{symbol}`.\nError: `{type(e).__name__}: {e}`\n\n"
            "Make sure the symbol is valid on Yahoo Finance (e.g. AAPL, BTC-USD, EURUSD=X).",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡", "NEUTRAL": "⚪"}.get(result.signal, "⚪")

    if quick:
        text = (
            f"{emoji} *{result.symbol}*  `${result.price:,.4f}` ({result.change_pct:+.2f}%)\n"
            f"Signal: *{result.signal}* · Confidence: *{result.confidence:.0f}%*\n"
            f"_Timeframe: {result.timeframe}_"
        )
    else:
        reasons = "\n".join(f"• {r}" for r in result.details.get("reasons", []))
        text = (
            f"{emoji} *{result.symbol}*  `${result.price:,.4f}` ({result.change_pct:+.2f}%)\n"
            f"*Signal: {result.signal}*  (confidence {result.confidence:.0f}%)\n"
            f"_Timeframe: {result.timeframe}_\n\n"
            f"*Key factors:*\n{reasons}\n\n"
            f"RSI: `{result.details.get('rsi')}`  |  "
            f"MACD: `{result.details.get('macd')}`\n"
            f"SMA20: `{result.details.get('sma20')}`  |  "
            f"SMA50: `{result.details.get('sma50')}`\n\n"
            f"_⚠️ Educational only — not financial advice._"
        )

    if with_chart and result.chart_bytes:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.UPLOAD_PHOTO)
        photo = InputFile(BytesIO(result.chart_bytes), filename=f"{result.symbol}_chart.png")
        await update.message.reply_photo(photo=photo, caption=text, parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    symbol = " ".join(context.args).strip() if context.args else None
    if not symbol:
        await update.message.reply_text(
            "Usage: `/analyze SYMBOL`\nExample: `/analyze BTC-USD`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    await _run_analysis(update, context, symbol, with_chart=True, quick=False)


async def signal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    symbol = " ".join(context.args).strip() if context.args else None
    if not symbol:
        await update.message.reply_text(
            "Usage: `/signal SYMBOL`\nExample: `/signal AAPL`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    await _run_analysis(update, context, symbol, with_chart=False, quick=True)


async def chart_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    symbol = " ".join(context.args).strip() if context.args else None
    if not symbol:
        await update.message.reply_text(
            "Usage: `/chart SYMBOL`\nExample: `/chart TSLA`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    await _run_analysis(update, context, symbol, with_chart=True, quick=False)


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text or text.startswith("/"):
        return
    if len(text) > 20 or " " in text:
        await update.message.reply_text(
            "Send a single ticker symbol (e.g. `AAPL`, `BTC-USD`) or use /help.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return
    await _run_analysis(update, context, text, with_chart=True, quick=False)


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
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler))
    app.add_error_handler(error_handler)

    logger.info("Bot starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
