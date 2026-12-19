"""Telegram Chatbot tương tác cho Hệ thống Dự báo EPB & RTK-GNSS Việt Nam.

Các lệnh hỗ trợ trên Telegram:
  /start, /help  - Xem hướng dẫn & danh sách lệnh
  /dubao         - Xem dự báo rủi ro EPB 3 miền (Bắc / Trung / Nam) & khuyến nghị RTK/UAV
  /swpc          - Xem nhanh chỉ số gió Mặt Trời & bão từ thời gian thực (NOAA SWPC)
  /web           - Mở link Web App bản đồ 3D trực tuyến

Chạy bot (long-polling):
  python -m src.telegram_bot
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.stdout is None:
    _log_f = open(ROOT / "data" / "telegram_bot.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = _log_f
    sys.stderr = _log_f
elif getattr(sys.stdout, "encoding", None) and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import live_forecast, send_alert  # noqa: E402

WEB_APP_URL = "https://vn-epb-rtk-forecast-57mcejdfsncm9vthegm3at.streamlit.app/"


def _fmt_num(val: float, fmt: str = ".1f", suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if isinstance(val, (int, float)) and np.isfinite(val) else "N/A"


def handle_command(cmd_text: str) -> str:
    """Xử lý lệnh chat từ người dùng và trả về nội dung Markdown."""
    cmd = cmd_text.strip().split()[0].split("@")[0].lower()

    if cmd in ("/start", "/help"):
        return (
            "🛰️ *Bot Dự báo Nhiễu Tầng điện ly EPB & RTK-GNSS Việt Nam*\n\n"
            "Các lệnh bạn có thể dùng:\n"
            "• `/dubao` — Dự báo xác suất EPB 3 miền (Bắc/Trung/Nam) & khuyến nghị RTK/UAV\n"
            "• `/swpc` — Chỉ số gió Mặt Trời & bão địa từ thời gian thực (NOAA SWPC)\n"
            "• `/web` — Link mở nhanh Web App 3D trực tuyến\n"
            "• `/help` — Hiện lại hướng dẫn này\n\n"
            f"🌐 Web App: {WEB_APP_URL}"
        )

    if cmd == "/web":
        return f"🌐 *Web App Dự báo EPB & Bản đồ 3D Việt Nam:*\n{WEB_APP_URL}"

    if cmd == "/swpc":
        live = live_forecast.run_live_forecast(save_log=False)
        sw = live["swpc"]
        return (
            f"☀️ *CHỈ SỐ THỜI TIẾT KHÔNG GIAN (NOAA SWPC)*\n"
            f"🕒 {live['now_vn']} | 📡 {live['freshness']['swpc']}\n\n"
            f"• Từ trường `Bz (GSM)`: *{_fmt_num(sw.get('bz_gsm'), '.2f', ' nT')}* (thấp nhất 6h: {_fmt_num(sw.get('bz_min_6h'), '.2f', ' nT')})\n"
            f"• Tốc độ gió Mặt Trời `v_sw`: *{_fmt_num(sw.get('v_sw'), '.0f', ' km/s')}*\n"
            f"• Điện trường `Ey`: *{_fmt_num(sw.get('ey_mvm'), '.2f', ' mV/m')}* (cao nhất 6h: {_fmt_num(sw.get('ey_max_6h'), '.2f', ' mV/m')})\n"
            f"• Chỉ số bão từ `Kp`: *{_fmt_num(sw.get('kp'), '.1f')}* | `Dst`: *{_fmt_num(sw.get('dst'), '.0f', ' nT')}*\n"
            f"• Bức xạ Mặt Trời `F10.7`: *{_fmt_num(sw.get('f107'), '.0f', ' sfu')}*"
        )

    if cmd in ("/dubao", "/forecast", "/status"):
        live = live_forecast.run_live_forecast()
        fc = live["forecast_df"]
        if fc.empty:
            return "⚠️ Hiện chưa có dữ liệu mô hình để dự báo."

        lines = [
            f"📡 *DỰ BÁO EPB & RỦI RO RTK-GNSS / UAV*",
            f"🕒 {live['now_vn']} | {live['mode_label']}",
            f"🎯 Độ tin cậy dữ liệu: *{live['data_confidence']}%*",
            "",
        ]
        for tgt, name in [
            ("north", "Bắc Bộ (18°–24°N)"),
            ("central", "Trung Bộ (12°–18°N)"),
            ("south", "Nam Bộ (6°–12°N)"),
        ]:
            sub = fc[fc["target"] == tgt]
            if sub.empty:
                continue
            idx_max = sub["prob"].idxmax()
            p_max = float(sub.loc[idx_max, "prob"])
            m_th = float(sub.loc[idx_max, "threshold"]) if "threshold" in sub.columns else None
            peak_lt = str(sub.loc[idx_max, "lt_label"])
            lvl = send_alert._risk_level(p_max, m_th)
            icon = {"ĐỎ": "🔴", "VÀNG": "🟡", "XANH": "🟢"}[lvl]
            lines.append(f"{icon} *{name}*: {lvl} (`{p_max*100:.1f}%` lúc `{peak_lt}`)")

        vn_sub = fc[fc["target"] == "vn"]
        if not vn_sub.empty:
            v_idx = vn_sub["prob"].idxmax()
            vn_lvl = send_alert._risk_level(
                float(vn_sub.loc[v_idx, "prob"]),
                float(vn_sub.loc[v_idx, "threshold"]) if "threshold" in vn_sub.columns else None,
            )
        else:
            vn_lvl = "XANH"
        if vn_lvl == "ĐỎ":
            advice = "Tạm dừng đo RTK độ chính xác cao & hạn chế bay UAV buổi tối."
        elif vn_lvl == "VÀNG":
            advice = "Thời gian Fix RTK có thể chậm; hạn chế bay UAV ngoài tầm nhìn (BVLOS)."
        else:
            advice = "Điều kiện tầng điện ly ổn định, hoạt động RTK/UAV bình thường."

        lines.extend(["", f"👉 *Khuyến nghị:* {advice}", f"🌐 Chi tiết 3D: {WEB_APP_URL}"])
        return "\n".join(lines)

    return "Lệnh chưa hỗ trợ. Gửi `/help` để xem danh sách lệnh (`/dubao`, `/swpc`, `/web`)."


def _redact_token(text: object, token: str = "") -> str:
    s = str(text)
    if token:
        s = s.replace(token, "<REDACTED>")
    return re.sub(r"/bot[0-9A-Za-z:_-]+/", "/bot<REDACTED>/", s)


def _log(msg: str, token: str = "") -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {_redact_token(msg, token)}", flush=True)


def _send_reply(token: str, chat_id: int | str, text: str, session: requests.Session | None = None) -> None:
    client = session or requests
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown", "disable_web_page_preview": True}
    for att in range(2):
        try:
            r = client.post(url, json=payload, timeout=15)
            if r.ok:
                return
            # Nếu Telegram từ chối cú pháp Markdown, gửi lại dạng text thường
            if r.status_code == 400 and payload.get("parse_mode"):
                payload = {k: v for k, v in payload.items() if k != "parse_mode"}
                continue
            _log(f"sendMessage error {r.status_code}: {r.text}", token)
            return
        except requests.RequestException as exc:
            if att == 0:
                time.sleep(2)
                continue
            _log(f"sendMessage failed: {exc}", token)


def register_commands(token: str, session: requests.Session | None = None) -> dict:
    """Đăng ký menu lệnh `/` hiển thị sẵn trên khung chat Telegram."""
    client = session or requests
    commands = [
        {"command": "dubao", "description": "Dự báo EPB 3 miền & khuyến nghị RTK/UAV"},
        {"command": "swpc", "description": "Chỉ số gió Mặt Trời & bão từ (NOAA SWPC)"},
        {"command": "web", "description": "Mở Web App bản đồ 3D trực tuyến"},
        {"command": "help", "description": "Xem hướng dẫn sử dụng bot"},
    ]
    r = client.post(
        f"https://api.telegram.org/bot{token}/setMyCommands",
        json={"commands": commands},
        timeout=15,
    )
    return r.json()


def run_polling() -> None:
    send_alert.load_env_file()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if "TELEGRAM_BOT_TOKEN" in token:
        token = token.split("TELEGRAM_BOT_TOKEN", 1)[-1].lstrip(":= ").strip()
    if not token:
        raise RuntimeError("Thiếu TELEGRAM_BOT_TOKEN trong .env hoặc biến môi trường.")

    session = requests.Session()
    reg_ok = False
    try:
        reg = register_commands(token, session=session)
        reg_ok = bool(reg.get("ok"))
    except Exception as e:  # noqa: BLE001
        _log(f"Cảnh báo setMyCommands: {e}", token)
    _log(f"Bot đang chạy (setMyCommands={reg_ok})... Nhấn Ctrl+C để dừng.", token)

    offset = None
    err_streak = 0
    allowed_raw = os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS") or os.environ.get("TELEGRAM_CHAT_ID", "")
    if "TELEGRAM_CHAT_ID" in allowed_raw:
        allowed_raw = allowed_raw.split("TELEGRAM_CHAT_ID", 1)[-1].lstrip(":= ").strip()
    allowed_ids = {cid.strip() for cid in allowed_raw.split(",") if cid.strip().lstrip("-").isdigit()}
    last_cmd_ts: dict[str, float] = {}
    min_cmd_interval_sec = 10.0
    if not allowed_ids:
        _log("Cảnh báo bảo mật: chưa cấu hình TELEGRAM_CHAT_ID / TELEGRAM_ALLOWED_CHAT_IDS (bot sẽ từ chối mọi chat lạ).", token)
    while True:
        try:
            params = {"timeout": 25}
            if offset is not None:
                params["offset"] = offset
            r = session.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params, timeout=35)
            resp = r.json()
            if not resp.get("ok"):
                err_streak += 1
                wait = min(60, 5 * (2 ** min(err_streak - 1, 4)))
                _log(f"getUpdates API error {r.status_code}: {resp.get('description', resp)} (chờ {wait}s)", token)
                time.sleep(wait)
                continue
            err_streak = 0
            if not reg_ok:
                try:
                    reg_ok = bool(register_commands(token, session=session).get("ok"))
                    if reg_ok:
                        _log("Đã đăng ký lại setMyCommands=True sau khi có mạng.", token)
                except requests.RequestException as exc:
                    _log(f"Chưa thể đăng ký lại setMyCommands: {exc}", token)
            for upd in resp.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                text = (msg.get("text") or "").strip()
                chat_id = (msg.get("chat") or {}).get("id")
                if chat_id and text.startswith("/"):
                    cid_str = str(chat_id)
                    if not allowed_ids or cid_str not in allowed_ids:
                        _log(f"Từ chối truy cập trái phép từ chat_id={cid_str} ({text[:32]})", token)
                        continue
                    now_ts = time.monotonic()
                    if now_ts - last_cmd_ts.get(cid_str, 0.0) < min_cmd_interval_sec:
                        _log(f"Giới hạn tần suất chat_id={cid_str} ({text[:32]})", token)
                        continue
                    last_cmd_ts[cid_str] = now_ts
                    reply = handle_command(text)
                    _send_reply(token, chat_id, reply, session=session)
                    _log(f"[{chat_id}] {text} -> replied", token)
        except KeyboardInterrupt:
            _log("Đã dừng bot.", token)
            break
        except Exception as e:  # noqa: BLE001
            err_streak += 1
            wait = min(60, 5 * (2 ** min(err_streak - 1, 4)))
            # Đóng và mở lại Session sau lỗi socket/SSL để tránh giữ kết nối chết sau khi máy sleep/wake
            if isinstance(e, requests.exceptions.RequestException):
                try:
                    session.close()
                except OSError as close_exc:
                    _log(f"Lỗi đóng HTTP session: {close_exc}", token)
                session = requests.Session()
            # Giảm spam log: chỉ in lỗi mạng liên tiếp lần 1, 2, 5, 10, ...
            if err_streak <= 2 or err_streak % 5 == 0:
                _log(f"Lỗi polling (#{err_streak}, chờ {wait}s): {e}", token)
            time.sleep(wait)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Telegram Chatbot EPB / RTK-GNSS.")
    ap.add_argument("--test-cmd", default="", help="Chạy thử một lệnh (vd: /dubao) mà không mở polling.")
    args = ap.parse_args()
    if args.test_cmd:
        print(handle_command(args.test_cmd))
    else:
        run_polling()
