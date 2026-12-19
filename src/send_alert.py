"""Module gửi cảnh báo Telegram Bot khi xác suất EPB miền Bắc/Trung/Nam vượt ngưỡng VÀNG/ĐỎ.

Cấu hình qua biến môi trường hoặc file .env ở thư mục gốc dự án:
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...

Cơ chế chống spam (Cooldown 3 giờ):
  Lưu trạng thái lần gửi gần nhất vào data/alert_state.json; không gửi lặp lại
  trong vòng 3 giờ cho cùng mức cảnh báo (trừ khi mức cảnh báo tăng lên, ví dụ VÀNG -> ĐỎ).

Chạy thử (không gửi thật):
  python -m src.send_alert --dry-run
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import live_forecast  # noqa: E402

ALERT_STATE_PATH = ROOT / "data" / "alert_state.json"
COOLDOWN_SECONDS = 3 * 3600

LEVEL_RANK = {"XANH": 0, "VÀNG": 1, "ĐỎ": 2}
BAND_NAMES = {
    "north": "Bắc Bộ (18°–24°N)",
    "central": "Trung Bộ (12°–18°N)",
    "south": "Nam Bộ (6°–12°N)",
}


def load_env_file(env_path: Path | None = None) -> None:
    """Đọc file .env đơn giản (KEY=VALUE) nếu biến chưa có trong os.environ."""
    p = env_path or (ROOT / ".env")
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _risk_level(prob: float, model_thresh: float | None = None) -> str:
    # Kẹp ngưỡng TSS vào [0.45, 0.65] thay vì fallback về 0.45 khi th > 0.70 (tránh báo VÀNG giả ở th=0.71..0.79)
    if model_thresh is None or not (0.0 < float(model_thresh) < 1.0):
        yellow_th = 0.50
    else:
        yellow_th = min(0.65, max(0.45, float(model_thresh)))
    red_th = max(0.75, yellow_th + 0.10)
    if prob >= red_th:
        return "ĐỎ"
    if prob >= yellow_th:
        return "VÀNG"
    return "XANH"


def _effective_yellow_thresh(model_thresh: float | None) -> float:
    if model_thresh is None or not (0.0 < float(model_thresh) < 1.0):
        return 0.50
    return min(0.65, max(0.45, float(model_thresh)))


def _load_state() -> dict:
    if ALERT_STATE_PATH.exists():
        try:
            return json.loads(ALERT_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state(state: dict) -> None:
    ALERT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ALERT_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def build_alert_payload(live: dict) -> tuple[str, str]:
    """Tạo (highest_level, message_text) từ kết quả run_live_forecast()."""
    fc = live.get("forecast_df")
    if fc is None or fc.empty:
        return "XANH", ""

    alerts = []
    highest = "XANH"
    for tgt in ("north", "central", "south"):
        sub = fc[fc["target"] == tgt]
        if sub.empty:
            continue
        best_lvl, best_prob, best_th, best_lt = "XANH", -1.0, 0.50, ""
        for _, row in sub.iterrows():
            p = float(row["prob"])
            m_th = float(row["threshold"]) if "threshold" in sub.columns else None
            lvl = _risk_level(p, m_th)
            if (LEVEL_RANK[lvl] > LEVEL_RANK[best_lvl]) or (
                LEVEL_RANK[lvl] == LEVEL_RANK[best_lvl] and p > best_prob
            ):
                best_lvl = lvl
                best_prob = p
                best_th = _effective_yellow_thresh(m_th)
                best_lt = str(row["lt_label"])
        if LEVEL_RANK[best_lvl] > LEVEL_RANK[highest]:
            highest = best_lvl
        if best_lvl in ("VÀNG", "ĐỎ"):
            icon = "🔴" if best_lvl == "ĐỎ" else "🟡"
            alerts.append(
                f"{icon} {BAND_NAMES[tgt]}: *{best_lvl}* ({best_prob*100:.1f}% ≥ {best_th*100:.0f}% lúc {best_lt})"
            )

    if not alerts:
        return "XANH", ""

    sw = live.get("swpc", {})
    conf = live.get("data_confidence", 0)
    lines = [
        f"⚠️ *CẢNH BÁO NHIỄU TẦNG ĐIỆN LY EPB / RTK-GNSS — MỨC {highest}*",
        f"🕒 {live.get('now_vn', '--')} | Chế độ: {live.get('mode_label', '--')}",
        f"📊 Độ tin cậy dữ liệu: *{conf}%*",
        "",
        *alerts,
        "",
        f"☀️ SWPC: Bz={sw.get('bz_gsm', float('nan')):.1f} nT | v={sw.get('v_sw', float('nan')):.0f} km/s | Kp={sw.get('kp', float('nan')):.1f}",
        "👉 Khuyến nghị: Kiểm tra kỹ Fix RTK và hạn chế bay UAV tầm xa vào khung giờ cao điểm.",
        "🌐 Chi tiết 3D: https://vn-epb-rtk-forecast-57mcejdfsncm9vthegm3at.streamlit.app/",
    ]
    return highest, "\n".join(lines)


def send_telegram_alert(dry_run: bool = False, force: bool = False) -> dict:
    """Kiểm tra dự báo hiện tại và gửi Telegram nếu vượt ngưỡng VÀNG/ĐỎ và hết cooldown 3h."""
    load_env_file()
    live = live_forecast.run_live_forecast()
    highest, msg = build_alert_payload(live)

    if highest == "XANH" or not msg:
        return {"sent": False, "reason": "Tất cả các miền đều ở mức XANH (dưới ngưỡng cảnh báo).", "level": highest}

    now_utc = datetime.now(timezone.utc)
    state = _load_state()
    last_lvl = state.get("last_level", "XANH")
    last_ts_str = state.get("last_sent_utc")

    if not force and last_ts_str:
        try:
            last_ts = datetime.fromisoformat(last_ts_str)
            elapsed = (now_utc - last_ts).total_seconds()
            if elapsed < COOLDOWN_SECONDS and LEVEL_RANK.get(highest, 0) <= LEVEL_RANK.get(last_lvl, 0):
                rem_min = int((COOLDOWN_SECONDS - elapsed) // 60)
                return {
                    "sent": False,
                    "reason": f"Đang trong cooldown 3h cho mức {last_lvl} (còn {rem_min} phút).",
                    "level": highest,
                    "message": msg,
                }
        except (ValueError, TypeError) as exc:
            print(f"[send_alert] Invalid alert_state timestamp ({last_ts_str}): {exc}", file=sys.stderr)

    if dry_run:
        return {"sent": False, "dry_run": True, "level": highest, "message": msg}

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if "TELEGRAM_BOT_TOKEN" in token:
        token = token.split("TELEGRAM_BOT_TOKEN", 1)[-1].lstrip(":= ").strip()
    if "TELEGRAM_CHAT_ID" in chat_id:
        chat_id = chat_id.split("TELEGRAM_CHAT_ID", 1)[-1].lstrip(":= ").strip()
    if not token or not chat_id:
        return {
            "sent": False,
            "reason": "Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID trong .env / biến môi trường.",
            "level": highest,
            "message": msg,
        }

    resp = _post_telegram_with_retry(token, chat_id, msg)
    if not resp.ok:
        safe_text = resp.text.replace(token, "<REDACTED>")
        raise RuntimeError(f"Telegram API error {resp.status_code}: {safe_text}")

    _save_state({
        "last_level": highest,
        "last_sent_utc": now_utc.isoformat(),
        "last_sent_vn": live.get("now_vn"),
    })
    return {"sent": True, "level": highest, "message": msg}


def _post_telegram_with_retry(
    token: str,
    chat_id: str,
    msg: str,
    attempts: int = 3,
    backoff_sec: float = 2.0,
) -> requests.Response:
    """Gửi tin nhắn Telegram kèm retry/backoff cho lỗi mạng tạm thời, 429 hoặc 5xx."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg, "parse_mode": "Markdown", "disable_web_page_preview": True}
    last_err: Exception | None = None
    for i in range(attempts):
        try:
            resp = requests.post(url, json=payload, timeout=20)
            if resp.ok or (resp.status_code not in (429,) and resp.status_code < 500):
                return resp
            if i < attempts - 1:
                wait = backoff_sec * (2 ** i)
                if resp.status_code == 429:
                    try:
                        wait = max(wait, float(resp.json().get("parameters", {}).get("retry_after", wait)))
                    except (ValueError, TypeError) as exc:
                        print(f"[send_alert] Could not parse retry_after: {exc}", file=sys.stderr)
                time.sleep(wait)
                continue
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if i < attempts - 1:
                time.sleep(backoff_sec * (2 ** i))
    safe_msg = str(last_err).replace(token, "<REDACTED>") if last_err else "unknown error"
    raise RuntimeError(f"Telegram API request failed after {attempts} attempts: {safe_msg}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gửi cảnh báo Telegram EPB / RTK-GNSS.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ chạy dự báo và in nội dung tin nhắn, không gửi.")
    parser.add_argument("--force", action="store_true", help="Bỏ qua cooldown 3 giờ.")
    args = parser.parse_args()

    out = send_telegram_alert(dry_run=args.dry_run, force=args.force)
    print(json.dumps(out, ensure_ascii=False, indent=2))
