#!/usr/bin/env python3
# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""Локальный Windows-агент сканера → Flask API."""
from __future__ import annotations
import argparse
import base64
from contextlib import nullcontext
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2

try:
    import requests
except ImportError:
    print("Установите: pip install requests")
    sys.exit(1)

API_BASE = os.environ.get("FP_API", "http://localhost:8080/api")
CAPTURE_TIMEOUT = float(os.environ.get("FP_TIMEOUT", "15"))
SENSOR_INDEX = int(os.environ.get("FP_SENSOR_INDEX", "0"))
_API_KEY_CACHE: str | None = None


def _headers() -> dict:
    global _API_KEY_CACHE
    if _API_KEY_CACHE is None:
        key = os.environ.get("FP_API_KEY", "")
        if not key:
            key_file = Path(__file__).parent / ".fp_api_key"
            if key_file.is_file():
                key = key_file.read_text(encoding="utf-8").strip()
        _API_KEY_CACHE = key
    return {"X-Api-Key": _API_KEY_CACHE} if _API_KEY_CACHE else {}


def _open_scanner(mode: str):
    if mode == "mock":
        return nullcontext(None)
    from scanner import get_capture
    print(f"[agent] mode={mode}, python={64 if sys.maxsize > 2**32 else 32}-bit")
    try:
        return get_capture(mode, timeout_sec=CAPTURE_TIMEOUT, sensor_index=SENSOR_INDEX)
    except Exception as e:
        print(f"[!] Не удалось открыть сканер: {e}")
        sys.exit(1)


def _grab_scan(cap, mode: str, mock_seed: int | None = None, out_path: str | None = None) -> tuple[str | None, bytes | None]:
    """Снять отпечаток: вернуть (путь_к_файлу, шаблон_ZK_или_None)."""
    path = out_path or str(Path(tempfile.gettempdir()) / "stfe200_scan.bmp")
    if mode == "mock":
        from scanner import MockCapture
        seed = mock_seed if mock_seed is not None else random.randint(1, 10_000_000)
        MockCapture(seed=seed).capture_to_file(path)
        print(f"[MOCK] Демо-отпечаток (seed={seed}, не настоящий палец): {path}")
        return path, None
    try:
        img, tpl = cap.capture_with_template()
        if tpl:
            return None, tpl
        cv2.imwrite(path, img)
        print(f"[ST-FE200] Захват сохранён: {path}")
        return path, None
    except RuntimeError as e:
        print(f"[!] Реальный сканер недоступен: {e}")
    except Exception as e:
        print(f"[!] Ошибка SDK: {e}")

    env_img = os.environ.get("FP_IMAGE")
    if env_img and os.path.isfile(env_img):
        print(f"[FILE] Используется изображение: {env_img}")
        return env_img, None

    print("[!] Скан не получен: сканер недоступен. Для демо без сканера: set FP_MODE=mock")
    sys.exit(1)


def _post(endpoint: str, data: dict | None = None, image_path: str | None = None, template: bytes | None = None):
    url = f"{API_BASE.rstrip('/')}/{endpoint.lstrip('/')}"
    payload = dict(data or {})
    if template is not None:
        payload["template_b64"] = base64.b64encode(template).decode("ascii")
        r = requests.post(url, data=payload, headers=_headers(), timeout=30)
    elif image_path:
        with open(image_path, "rb") as f:
            r = requests.post(url, files={"image": f}, data=payload, headers=_headers(), timeout=30)
    else:
        r = requests.post(url, data=payload, headers=_headers(), timeout=30)
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {"error": r.text}


def cmd_auth(args):
    mode = os.environ.get("FP_MODE", "libzkfp").lower()
    with _open_scanner(mode) as cap:
        path, tpl = _grab_scan(cap, mode)
    code, data = _post("fingerprint/authenticate", image_path=path, template=tpl)
    if code == 200 and data.get("access"):
        print(f"ДОСТУП РАЗРЕШЁН: {data.get('name')} ({data.get('role')})  сходство={data.get('similarity')}")
    else:
        print(f"ДОСТУП ЗАПРЕЩЁН  (сходство={data.get('similarity', 0)})")
        if data.get("error"):
            print("  ", data["error"])
    return code == 200 and data.get("access")


def cmd_watch(args):
    """Постоянный режим: сканер ждёт палец → проверка → снова ждёт."""
    from scanner import get_capture

    mode = os.environ.get("FP_MODE", "libzkfp")
    delay = float(getattr(args, "delay", 0.8) or 0.8)
    print(f"[watch] Режим постоянного контроля. mode={mode}")
    print("[watch] Ctrl+C — остановка. Прикладывайте палец к сканеру…")
    try:
        cap = get_capture(mode, timeout_sec=CAPTURE_TIMEOUT, sensor_index=SENSOR_INDEX)
    except Exception as e:
        print(f"[watch] Не удалось открыть сканер: {e}")
        sys.exit(1)

    path = str(Path(tempfile.gettempdir()) / "stfe200_watch.bmp")
    try:
        with cap:
            while True:
                try:
                    img, tpl = cap.capture_with_template()
                except RuntimeError as e:
                    # таймаут ожидания пальца — просто ждём снова
                    print(f"[watch] {e} — жду снова…")
                    continue
                ts = time.strftime("%H:%M:%S")
                try:
                    if tpl:
                        code, data = _post("fingerprint/authenticate", template=tpl)
                    else:
                        cv2.imwrite(path, img)
                        code, data = _post("fingerprint/authenticate", image_path=path)
                except requests.RequestException as e:
                    print(f"[{ts}] ОШИБКА СЕТИ: {e}")
                    time.sleep(delay)
                    continue
                if code == 200 and data.get("access"):
                    print(f"[{ts}] ДОСТУП: {data.get('name')} ({data.get('role')}) sim={data.get('similarity')}")
                else:
                    print(f"[{ts}] ОТКАЗ  sim={data.get('similarity', 0)} {data.get('error', '')}")
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[watch] Остановлено.")


def collect_enroll_scans(session_id: str, done: int, need: int, cap=None, mode: str | None = None,
                         mock_seed: int | None = None) -> bool:
    """Досканировать палец до need согласованных сканов (как на сайте)."""
    mode = (mode or os.environ.get("FP_MODE", "libzkfp")).lower()
    if mock_seed is None and mode == "mock":
        mock_seed = random.randint(1, 10_000_000)
    ctx = nullcontext(cap) if cap is not None else _open_scanner(mode)
    with ctx as active_cap:
        while done < need:
            print(f"Скан {done + 1}/{need}: снимите палец и приложите снова...")
            path, tpl = _grab_scan(active_cap, mode, mock_seed=mock_seed)
            code, data = _post("fingerprint/enroll/verify", {"session_id": session_id},
                               image_path=path, template=tpl)
            if code == 200:
                done = data.get("samples_done", done + 1)
                print(f"   принят (сходство {data.get('similarity')})")
                continue
            print("  ", data.get("error", data))
            if code == 400:          # не совпал с предыдущими — пробуем ещё раз
                continue
            return False             # дубль (409) или сессия истекла (404)
    return True


def cmd_enroll_start(args):
    """Регистрация из консоли, шаг 1: снять все 3 скана одного пальца."""
    mode = os.environ.get("FP_MODE", "libzkfp").lower()
    mock_seed = random.randint(1, 10_000_000) if mode == "mock" else None
    with _open_scanner(mode) as cap:
        path, tpl = _grab_scan(cap, mode, mock_seed=mock_seed)
        code, data = _post("fingerprint/enroll/start", image_path=path, template=tpl)
        if code != 200:
            print(data.get("error", data))
            return None
        sid = data["session_id"]
        need = data.get("samples_needed", 3)
        print(f"Скан 1/{need} принят")
        if not collect_enroll_scans(sid, data.get("samples_done", 1), need,
                                    cap=cap, mode=mode, mock_seed=mock_seed):
            return None
    print("Все сканы согласованы. Подтвердите регистрацию:")
    print(f'   python agent_stfe200.py enroll-confirm --session {sid} --name "ФИО" --role student')
    return sid


def cmd_enroll_confirm(args):
    """Шаг 2: сохранить человека. Недостающие сканы (если есть) снимаются здесь же."""
    if not args.session or not args.name:
        print("--session и --name обязательны")
        sys.exit(1)
    form = {
        "session_id": args.session,
        "name": args.name,
        "role": args.role or "student",
        "department": args.department or "",
        "email": args.email or "",
        "phone": args.phone or "",
    }
    code, data = _post("fingerprint/enroll/confirm", form)
    if code == 400 and "samples_needed" in data:
        print(data.get("error"))
        if not collect_enroll_scans(args.session, data["samples_done"], data["samples_needed"]):
            return False
        code, data = _post("fingerprint/enroll/confirm", form)
    if code == 200:
        print(f"Зарегистрирован: {data.get('name')} (id={data.get('user_id')}), "
              f"шаблонов {data.get('templates')}")
        if data.get("temp_password"):
            print(f"   временный пароль: {data['temp_password']}")
    else:
        print(data.get("error", data))
    return code == 200


def cmd_add_fp(args):
    if not args.uid:
        print("--uid обязателен")
        sys.exit(1)
    # Замена отпечатка: 3 согласованных скана, как при регистрации
    mode = os.environ.get("FP_MODE", "libzkfp").lower()
    mock_seed = random.randint(1, 10_000_000) if mode == "mock" else None
    extra = {}
    with _open_scanner(mode) as cap:
        while True:
            path, tpl = _grab_scan(cap, mode, mock_seed=mock_seed)
            code, data = _post(f"users/{args.uid}/fingerprint", extra, image_path=path, template=tpl)
            if code != 200:
                print(data.get("error", data))
                if code == 400 and extra:
                    print("Повторите скан того же пальца.")
                    continue
                return False
            if data.get("status") == "awaiting_samples":
                extra = {"session_id": data["session_id"]}
                print(data.get("message", "Скан принят. Приложите палец снова..."))
                continue
            print(f"{data.get('message', 'Отпечаток заменён')} (id={args.uid})")
            return True


def main():
    parser = argparse.ArgumentParser(description="Агент сканера → пропускная система")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auth", help="Однократная проверка доступа")
    p_watch = sub.add_parser("watch", help="Постоянный режим: ждать палец → проверка → снова")
    p_watch.add_argument("--delay", type=float, default=0.8, help="Пауза после проверки, сек")
    sub.add_parser("enroll-start", help="Начать регистрацию: 3 скана одного пальца")
    p_conf = sub.add_parser("enroll-confirm", help="Сохранить человека после сканов")
    p_conf.add_argument("--session", required=True)
    p_conf.add_argument("--name", required=True)
    p_conf.add_argument("--role", default="student", choices=["student", "teacher", "staff", "operator", "admin"])
    p_conf.add_argument("--department", default="")
    p_conf.add_argument("--email", default="")
    p_conf.add_argument("--phone", default="")
    p_add = sub.add_parser("add-fp", help="Заменить отпечаток пользователя (3 скана)")
    p_add.add_argument("--uid", type=int, required=True)
    args = parser.parse_args()
    if args.cmd == "auth":
        sys.exit(0 if cmd_auth(args) else 1)
    elif args.cmd == "watch":
        cmd_watch(args)
    elif args.cmd == "enroll-start":
        cmd_enroll_start(args)
    elif args.cmd == "enroll-confirm":
        sys.exit(0 if cmd_enroll_confirm(args) else 1)
    elif args.cmd == "add-fp":
        sys.exit(0 if cmd_add_fp(args) else 1)


if __name__ == "__main__":
    main()
