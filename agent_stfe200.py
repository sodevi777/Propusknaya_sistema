#!/usr/bin/env python3
"""Локальный Windows-агент сканера → Flask API."""
from __future__ import annotations
import argparse
import os
import sys
import tempfile
from pathlib import Path

try:
    import requests
except ImportError:
    print("Установите: pip install requests")
    sys.exit(1)

API_BASE = os.environ.get("FP_API", "http://localhost:8080/api")
CAPTURE_TIMEOUT = float(os.environ.get("FP_TIMEOUT", "15"))
SENSOR_INDEX = int(os.environ.get("FP_SENSOR_INDEX", "0"))


def capture_fingerprint(out_path: str | None = None) -> str:
    path = out_path or str(Path(tempfile.gettempdir()) / "stfe200_scan.bmp")
    try:
        from scanner import get_capture
        mode = os.environ.get("FP_MODE", "libzkfp")
        print(f"[agent] mode={mode}, python={64 if sys.maxsize > 2**32 else 32}-bit")
        cap = get_capture(mode, timeout_sec=CAPTURE_TIMEOUT, sensor_index=SENSOR_INDEX)
        with cap:
            cap.capture_to_file(path)
        print(f"[ST-FE200] Захват сохранён: {path}")
        return path
    except RuntimeError as e:
        print(f"[!] Реальный сканер недоступен: {e}")
    except Exception as e:
        print(f"[!] Ошибка SDK: {e}")

    env_img = os.environ.get("FP_IMAGE")
    if env_img and os.path.isfile(env_img):
        print(f"[FILE] Используется изображение: {env_img}")
        return env_img

    try:
        from scanner import MockCapture
        MockCapture(seed=42).capture_to_file(path)
        print(f"[MOCK] Сгенерирован тестовый отпечаток: {path}")
        return path
    except Exception as e:
        print(f"[!] Mock тоже не сработал: {e}")
    sys.exit(1)


def post_image(endpoint: str, image_path: str, extra: dict | None = None):
    url = f"{API_BASE.rstrip('/')}/{endpoint.lstrip('/')}"
    files = {"image": open(image_path, "rb")}
    data = extra or {}
    headers = {}
    api_key = os.environ.get("FP_API_KEY", "")
    if not api_key:
        key_file = Path(__file__).parent / ".fp_api_key"
        if key_file.is_file():
            api_key = key_file.read_text(encoding="utf-8").strip()
    if api_key:
        headers["X-Api-Key"] = api_key
    r = requests.post(url, files=files, data=data, headers=headers, timeout=30)
    try:
        return r.status_code, r.json()
    except Exception:
        return r.status_code, {"error": r.text}


def cmd_auth(args):
    path = capture_fingerprint()
    code, data = post_image("fingerprint/authenticate", path)
    if code == 200 and data.get("access"):
        print(f"ДОСТУП РАЗРЕШЁН: {data.get('name')} ({data.get('role')})  сходство={data.get('similarity')}")
    else:
        print(f"ДОСТУП ЗАПРЕЩЁН  (сходство={data.get('similarity', 0)})")
        if data.get("error"):
            print("  ", data["error"])
    return code == 200 and data.get("access")


def cmd_watch(args):
    """Постоянный режим: сканер ждёт палец → проверка → снова ждёт."""
    import time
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
                    cap.capture_to_file(path)
                except RuntimeError as e:
                    # таймаут ожидания пальца — просто ждём снова
                    print(f"[watch] {e} — жду снова…")
                    continue
                except KeyboardInterrupt:
                    raise
                code, data = post_image("fingerprint/authenticate", path)
                ts = time.strftime("%H:%M:%S")
                if code == 200 and data.get("access"):
                    print(f"[{ts}] ДОСТУП: {data.get('name')} ({data.get('role')}) sim={data.get('similarity')}")
                else:
                    print(f"[{ts}] ОТКАЗ  sim={data.get('similarity', 0)} {data.get('error', '')}")
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\n[watch] Остановлено.")
    finally:
        try:
            cap.close()
        except Exception:
            pass


def cmd_enroll_start(args):
    path = capture_fingerprint()
    code, data = post_image("fingerprint/enroll/start", path)
    if code == 200:
        print("Первый скан принят")
        print(f"   session_id = {data['session_id']}")
        print(f'   python agent_stfe200.py enroll-confirm --session {data["session_id"]} --name "ФИО" --role student')
        return data["session_id"]
    print(data.get("error", data))
    return None


def cmd_enroll_confirm(args):
    if not args.session or not args.name:
        print("--session и --name обязательны")
        sys.exit(1)
    path = capture_fingerprint()
    extra = {
        "session_id": args.session,
        "name": args.name,
        "role": args.role or "student",
        "department": args.department or "",
        "email": args.email or "",
        "phone": args.phone or "",
    }
    code, data = post_image("fingerprint/enroll/confirm", path, extra=extra)
    if code == 200:
        print(f"Зарегистрирован: {data.get('name')} (id={data.get('user_id')}) сходство={data.get('similarity')}")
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
    extra = {}
    while True:
        path = capture_fingerprint()
        code, data = post_image(f"users/{args.uid}/fingerprint", path, extra=extra)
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
    sub.add_parser("enroll-start", help="Начать регистрацию (1-й скан)")
    p_conf = sub.add_parser("enroll-confirm", help="Подтвердить регистрацию (после сканов)")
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
