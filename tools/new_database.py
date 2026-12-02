# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""Начать с чистой базы: текущая БД переносится в backups/, создаётся новая.

    python tools/new_database.py

Сервер (python app.py) перед запуском нужно остановить. Старая база сохраняется
как backups/reset_fingerprints_ГГГГММДД_ЧЧММСС.db (автоматическая ротация бэкапов
её не удаляет). Восстановить: остановить сервер и скопировать файл обратно
в fingerprints.db. Ключи шифрования (.fp_secret.key) не меняются, поэтому старые
бэкапы остаются читаемыми.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "fingerprints.db"
BACKUPS = ROOT / "backups"


def server_running() -> bool:
    """Отвечает ли сервер. Проверка «файл занят» не работает: сервер открывает базу
    только на время запроса, и скрипт молча оставлял его с пустой базой без таблиц."""
    import urllib.request
    port = os.environ.get("PORT", "8080")
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2)
        return True
    except Exception:
        return False


def main() -> int:
    if server_running():
        print("Сервер запущен — остановите его (Ctrl+C в окне python app.py) и повторите.")
        print("Или создайте новую базу из браузера: «Пользователи» → «Новая база» (администратор).")
        return 1
    BACKUPS.mkdir(exist_ok=True)
    if DB.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = BACKUPS / f"reset_fingerprints_{ts}.db"
        try:
            os.replace(DB, dest)
        except PermissionError:
            print("База занята — остановите сервер (python app.py) и повторите.")
            return 1
        for suffix in ("-wal", "-shm", "-journal"):
            side = DB.with_name(DB.name + suffix)
            if side.exists():
                os.replace(side, dest.with_name(dest.name + suffix))
        print(f"Старая база перенесена: backups/{dest.name}")
    (ROOT / ".fp_autoscan").unlink(missing_ok=True)

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import app  # noqa: F401 — init_database() создаёт пустую базу и первого admin

    print(f"Создана новая база: {DB.name}")
    print(f"Вход: {app.DEFAULT_ADMIN_USER} / {app.DEFAULT_ADMIN_PASS} (сменить после входа)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
