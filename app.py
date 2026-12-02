# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""
Пропускная система — Flask-бэкенд
"""
from __future__ import annotations

from flask import Flask, g, jsonify, request, send_from_directory, session
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3, os, json, cv2, numpy as np, hashlib, uuid, tempfile, threading, secrets, time, base64
from datetime import datetime, timedelta
from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken

app = Flask(__name__)
# CORS не нужен: сайт и API на одном адресе. Раньше любой сайт мог слать
# запросы к API с куками вошедшего администратора (смягчалось только SameSite=Lax)

BASE_DIR     = Path(__file__).parent
DB_PATH      = str(BASE_DIR / "fingerprints.db")
BACKUP_DIR   = BASE_DIR / "backups"
TEMP_DIR     = Path(tempfile.gettempdir()) / "fp_enroll"
KEY_PATH     = BASE_DIR / ".fp_secret.key"
FLASK_SECRET = BASE_DIR / ".fp_flask_secret"
API_KEY_PATH = BASE_DIR / ".fp_api_key"
BACKUP_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)
for _old_cap in TEMP_DIR.glob("cap_*.bmp"):
    _old_cap.unlink(missing_ok=True)

ALLOWED_EXT  = {"bmp", "jpg", "jpeg", "png", "tif", "tiff"}
# Пороги и кодер — в fp_match.py (v5, ZKTeco libzkfp)
from fp_match import (
    ENROLL_PAIR_THRESHOLD,
    ENROLL_SAMPLES,
    FEATURE_VERSION,
    LEARN_DUP_SCORE,
    MATCH_THRESHOLD,
    MAX_LEARNED_TEMPLATES,
    RETRY_MAX_PER_PASS,
    RETRY_PAIR_SCORE,
    RETRY_WINDOW_SEC,
    closest_score,
    decide_access,
    encode_fingerprint_image,
    find_duplicate_owner,
    learning_decision,
    match_pair,
    pick_template_to_evict,
    retry_learnable,
    template_from_store,
    template_to_store,
)
import zk_sdk

# Самообучение базы можно выключить: FP_SELF_LEARN=0
SELF_LEARN = os.environ.get("FP_SELF_LEARN", "1") != "0"

MAX_ADMINS = 2
ROLE_LABELS = [
    ("student",  "Студент"),
    ("teacher",  "Преподаватель"),
    ("staff",    "Сотрудник"),
    ("operator", "Оператор"),
    ("admin",    "Администратор"),
]
ROLES = [r for r, _ in ROLE_LABELS]
ROLE_LABEL_RU = dict(ROLE_LABELS)
PRIVILEGED_ROLES = {"admin", "operator"}
ENROLL_SESSION_TTL_MINUTES = 30
CAPTURE_TTL_SEC = 600
DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "ChangeMe123"
# Через веб отдаём только страницы, стили, скрипты и картинки (белый список).
# Чёрный список пропускал memory.md, backlog.md, README.md и т.п.
STATIC_ALLOWED_EXT = {".html", ".css", ".js", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".webp"}
STATIC_ALLOWED_DIRS = {"", "js", "images"}
MAX_UPLOAD_MB = 10

if FLASK_SECRET.exists():
    app.secret_key = FLASK_SECRET.read_bytes()
else:
    app.secret_key = secrets.token_bytes(32)
    FLASK_SECRET.write_bytes(app.secret_key)
    try:
        os.chmod(FLASK_SECRET, 0o600)
    except Exception:
        pass

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=12)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024   # больше — 413

if API_KEY_PATH.exists():
    AGENT_API_KEY = API_KEY_PATH.read_text(encoding="utf-8").strip()
else:
    AGENT_API_KEY = secrets.token_hex(24)
    API_KEY_PATH.write_text(AGENT_API_KEY, encoding="utf-8")
    try:
        os.chmod(API_KEY_PATH, 0o600)
    except Exception:
        pass

def _load_or_create_key() -> bytes:
    if KEY_PATH.exists():
        return KEY_PATH.read_bytes()
    key = Fernet.generate_key()
    KEY_PATH.write_bytes(key)
    try:
        os.chmod(KEY_PATH, 0o600)
    except Exception:
        pass
    return key

_FERNET = Fernet(_load_or_create_key())


def encrypt_data(plain: str) -> str:
    if not plain:
        return plain
    return _FERNET.encrypt(plain.encode("utf-8")).decode("utf-8")


def decrypt_data(token: str) -> str:
    if not token:
        return token
    try:
        return _FERNET.decrypt(token.encode("utf-8")).decode("utf-8")
    except (InvalidToken, Exception):
        return token


def is_encrypted(token: str) -> bool:
    """Токен Fernet всегда начинается с «gAAAAA» (версия 0x80 в base64), а открытый
    вектор — с «[». Раньше проверяли расшифровкой: +2.7 с к каждому старту на 13 000 шаблонов."""
    return bool(token) and token.startswith("gAAAAA")


def count_admins(conn=None) -> int:
    own = conn is None
    if own:
        conn = get_db(readonly=True)
    try:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM users WHERE role='admin'")
        return int(c.fetchone()[0])
    finally:
        if own:
            conn.close()


def process_image_array(img: np.ndarray | None, template: bytes | None = None) -> dict:
    """Шаблон ZK скана: от сканера (template) или извлечённый из изображения."""
    return encode_fingerprint_image(img, template)


def process_image_path(path: str, template: bytes | None = None) -> dict:
    if template:
        return encode_fingerprint_image(None, template)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    return encode_fingerprint_image(None, None, image_path=path)


def load_image_from_request(file_storage) -> np.ndarray:
    if not file_storage or file_storage.filename == "":
        raise ValueError("Файл не передан")
    ext = file_storage.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"Недопустимый формат: .{ext}")
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Не удалось декодировать изображение")
    return img


_CAPTURES: dict[str, dict] = {}
_CAP_LOCK = threading.Lock()
# Сканер — одно устройство: одновременный второй захват не открыл бы его
# и раньше тихо подменялся демо-картинкой
_SCANNER_LOCK = threading.Lock()
CAPTURE_RATE_LIMIT = 20
CAPTURE_RATE_WINDOW = 60
_CAPTURE_RATE: dict[str, list[float]] = {}
_CAPTURE_RATE_LOCK = threading.Lock()


def _capture_rate_limited(addr: str) -> bool:
    now = time.time()
    cutoff = now - CAPTURE_RATE_WINDOW
    with _CAPTURE_RATE_LOCK:
        for k in list(_CAPTURE_RATE):
            _CAPTURE_RATE[k] = [t for t in _CAPTURE_RATE[k] if t > cutoff]
            if not _CAPTURE_RATE[k]:
                del _CAPTURE_RATE[k]
        hits = _CAPTURE_RATE.setdefault(addr, [])
        if len(hits) >= CAPTURE_RATE_LIMIT:
            return True
        hits.append(now)
        return False


def _purge_captures_locked():
    now = time.time()
    for k in [k for k, v in _CAPTURES.items() if now - v["ts"] > CAPTURE_TTL_SEC]:
        rec = _CAPTURES.pop(k)
        if rec.get("path"):
            try:
                Path(rec["path"]).unlink(missing_ok=True)
            except Exception:
                pass


def store_capture(img: np.ndarray, seed: int | None, source: str, template: bytes | None = None) -> str:
    cid = str(uuid.uuid4())
    path = None
    if template is None:
        path = str(TEMP_DIR / f"cap_{cid}.bmp")
        cv2.imwrite(path, img)
    with _CAP_LOCK:
        _purge_captures_locked()
        _CAPTURES[cid] = {"path": path, "ts": time.time(), "seed": seed, "source": source,
                          "template": template}
    return cid


def get_capture_record(cid: str) -> dict:
    with _CAP_LOCK:
        _purge_captures_locked()
        rec = _CAPTURES.get(cid)
        rec = dict(rec) if rec else None
    if not rec:
        raise ValueError("Скан не найден или истёк. Сделайте снимок заново.")
    return rec


def load_fp_from_payload():
    """Скан из запроса: файл `image`, готовый `template_b64` или `capture_id` со сканера."""
    if request.files.get("image"):
        return process_image_array(load_image_from_request(request.files["image"]))
    body = json_body()
    tpl_b64 = request.form.get("template_b64") or body.get("template_b64")
    if tpl_b64:
        try:
            tpl = base64.b64decode(tpl_b64, validate=True)
        except Exception as e:
            raise ValueError("Некорректный шаблон (template_b64)") from e
        if not tpl:
            raise ValueError("Пустой шаблон")
        return process_image_array(None, tpl)
    cid = request.form.get("capture_id") or body.get("capture_id")
    if cid:
        rec = get_capture_record(cid)
        if rec.get("template"):
            return process_image_array(None, rec["template"])
        path = rec.get("path")
        if not path:
            raise ValueError("Скан уже использован. Сделайте снимок заново.")
        try:
            return process_image_path(path)
        finally:
            with _CAP_LOCK:
                if cid in _CAPTURES:
                    _CAPTURES[cid]["path"] = None
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass
    raise ValueError("Нужен скан со сканера (capture_id) или файл image")


def scanner_mode() -> str:
    return os.environ.get("FP_MODE", "libzkfp").lower()


def web_scan_image(reuse_capture_id: str | None = None):
    """Один снимок со сканера. Демо-картинки — только при явном FP_MODE=mock.

    Раньше при недоступном сканере регистрация молча шла по демо-сканам,
    и человек получал в базе фальшивые шаблоны.
    """
    mode = scanner_mode()
    from scanner import MockCapture, get_capture
    if mode == "mock":
        seed = None
        if reuse_capture_id:
            with _CAP_LOCK:
                seed = (_CAPTURES.get(reuse_capture_id) or {}).get("seed")
        if seed is None:
            seed = secrets.randbelow(10_000_000) + 1
        return MockCapture(seed=seed).capture(), seed, "mock", None
    if not _SCANNER_LOCK.acquire(blocking=False):
        raise ScannerBusy("Сканер занят другим снимком. Подождите и повторите.")
    try:
        cap = get_capture(mode, timeout_sec=float(os.environ.get("FP_TIMEOUT", "12")),
                          sensor_index=int(os.environ.get("FP_SENSOR_INDEX", "0")))
        with cap:
            img, tpl = cap.capture_with_template()
            return img, None, "scanner", tpl
    except Exception as e:
        raise RuntimeError(f"Сканер недоступен: {str(e).splitlines()[0]}") from e
    finally:
        _SCANNER_LOCK.release()


class ScannerBusy(RuntimeError):
    pass


# RLock: вложенный get_db() в том же потоке не вешает сервер (обычный Lock — дедлок).
_DB_LOCK = threading.RLock()
# Открытые соединения текущего потока — чтобы закрыть «забытые» при исключении.
_DB_OPEN = threading.local()


def _open_conns() -> list:
    if not hasattr(_DB_OPEN, "conns"):
        _DB_OPEN.conns = []
    return _DB_OPEN.conns


class _LockedConn:
    def __init__(self, conn, locked: bool = True):
        self._conn = conn
        self._locked = locked
        self._closed = False

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def close(self):
        if self._closed:          # повторный close не должен снимать чужую блокировку
            return
        self._closed = True
        try:
            self._conn.close()
        finally:
            try:
                _open_conns().remove(self)
            except ValueError:
                pass
            if self._locked:
                _DB_LOCK.release()


def get_db(readonly: bool = False):
    if not readonly:
        _DB_LOCK.acquire()
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        if not readonly:
            # WAL + NORMAL: база переживает отключение питания (раньше MEMORY + OFF могли её испортить)
            conn.execute("PRAGMA synchronous=NORMAL")
    except Exception:
        if not readonly:
            _DB_LOCK.release()
        raise
    locked = _LockedConn(conn, locked=not readonly)
    _open_conns().append(locked)
    return locked


def release_thread_db() -> int:
    """Закрывает соединения, которые поток не закрыл (запрос упал с исключением).

    Незавершённые изменения откатываются, блокировка базы снимается — иначе
    одна ошибка навсегда вешает весь сервер, включая проверку доступа.
    """
    leaked = list(_open_conns())
    for conn in leaked:
        try:
            conn._conn.rollback()
        except Exception:
            pass
        conn.close()
    if leaked:
        print(f"[db] Закрыто незакрытых соединений после ошибки: {len(leaked)}")
    return len(leaked)


@app.teardown_request
def _db_teardown(exc):
    release_thread_db()


def _too_large():
    return jsonify({"error": f"Файл слишком большой (больше {MAX_UPLOAD_MB} МБ)"}), 413


@app.before_request
def _limit_upload():
    # До разбора запроса: иначе ошибку 413 перехватывали обработчики сканов и отдавали 400
    if request.content_length and request.content_length > app.config["MAX_CONTENT_LENGTH"]:
        return _too_large()


@app.errorhandler(413)
def _on_too_large(_e):
    return _too_large()


# Кэш шаблонов: id строки -> (hash, user_id, шаблон ZK) + тот же набор в кэше ZK
# (ZKFPM_DBInit), по которому идёт поиск 1:N. Расшифровка — один раз; при изменениях
# таблицы fingerprints кэш помечается dirty и досинхронизируется без чтения всей БД на проходе.
# Старые шаблоны (v4, до перехода на ZK) в поиск не попадают.
_GALLERY: dict[int, tuple] = {}
_GALLERY_OWNER: dict[int, int] = {}
_GALLERY_TEMPLATES: dict[int, bytes] = {}
_GALLERY_DIRTY = True
_GALLERY_LOCK = threading.RLock()
_MATCHER: "zk_sdk.ZKMatcher | None" = None


def gallery_matcher() -> "zk_sdk.ZKMatcher":
    global _MATCHER
    with _GALLERY_LOCK:
        if _MATCHER is None:
            _MATCHER = zk_sdk.matcher()   # кэш ZK один на процесс
        return _MATCHER


def _mark_gallery_dirty() -> None:
    global _GALLERY_DIRTY
    with _GALLERY_LOCK:
        _GALLERY_DIRTY = True


def _parse_row_template(enc: str) -> bytes | None:
    try:
        return template_from_store(decrypt_data(enc))
    except Exception:
        return None


def _sync_gallery(rows: list[tuple], decrypted: dict[int, bytes]) -> dict:
    """rows: (id, user_id, hash) всех шаблонов v5. decrypted: id -> шаблон для новых."""
    global _GALLERY_DIRTY
    with _GALLERY_LOCK:
        m = gallery_matcher()
        live = {}
        for tid, uid, h in rows:
            hit = _GALLERY.get(tid)
            if hit and hit[0] == h and hit[1] == uid:
                live[tid] = hit
            elif decrypted.get(tid):
                live[tid] = (h, int(uid), decrypted[tid])
        for tid in set(_GALLERY) - set(live):
            m.remove(tid)
        in_cache = m.fids()          # один раз: внутри цикла было O(n²) — 3 с на 13 000 шаблонов
        for tid, v in live.items():
            if tid not in in_cache or _GALLERY.get(tid) is not v:
                m.add(tid, v[2])
        _GALLERY.clear()
        _GALLERY.update(live)
        _GALLERY_OWNER.clear()
        _GALLERY_OWNER.update({tid: v[1] for tid, v in live.items()})
        _GALLERY_TEMPLATES.clear()
        _GALLERY_TEMPLATES.update({tid: v[2] for tid, v in live.items()})
        _GALLERY_DIRTY = False
        return {"matcher": m, "owner": _GALLERY_OWNER, "templates": _GALLERY_TEMPLATES}


def ensure_gallery_synced() -> None:
    """Синхронизировать кэш шаблонов с БД, если были изменения в таблице fingerprints."""
    with _GALLERY_LOCK:
        if not _GALLERY_DIRTY and _MATCHER is not None:
            return
        known_hashes = {tid: v[0] for tid, v in _GALLERY.items()}
    conn = get_db(readonly=True)
    try:
        c = conn.cursor()
        c.execute("SELECT id, user_id, fingerprint_hash FROM fingerprints WHERE version=?",
                  (FEATURE_VERSION,))
        rows = [(r["id"], r["user_id"], r["fingerprint_hash"]) for r in c.fetchall()]
        missing = [r[0] for r in rows if known_hashes.get(r[0]) != r[2]]
        decrypted = {}
        for s_ in range(0, len(missing), 500):
            part = missing[s_:s_ + 500]
            c.execute(f"SELECT id, feature_vector FROM fingerprints WHERE id IN ({','.join('?' * len(part))})", part)
            for r in c.fetchall():
                decrypted[r["id"]] = _parse_row_template(r["feature_vector"])
    finally:
        conn.close()
    _sync_gallery(rows, decrypted)


def warm_gallery():
    """Загрузить шаблоны в кэш ZK заранее (при старте сервера), чтобы первый проход не ждал.
    База занята только на чтение строк; расшифровка — уже без её блокировки."""
    t = time.time()
    conn = get_db(readonly=True)
    try:
        c = conn.cursor()
        c.execute("SELECT id, user_id, fingerprint_hash, feature_vector FROM fingerprints WHERE version=?",
                  (FEATURE_VERSION,))
        rows = [tuple(r) for r in c.fetchall()]
    finally:
        conn.close()
    decrypted = {tid: _parse_row_template(enc) for tid, _, _, enc in rows}
    try:
        g_ = _sync_gallery([(tid, uid, h) for tid, uid, h, _ in rows], decrypted)
        print(f"[gallery] Шаблонов ZK в памяти: {len(g_['owner'])} ({time.time() - t:.1f} с)")
    except zk_sdk.ZKUnavailable as e:
        print(f"[gallery] Алгоритм ZK недоступен: {e}")


def duplicate_error(template: bytes, exclude_user: int | None = None):
    """Ответ 409, если этот палец уже зарегистрирован на другого человека, иначе None."""
    ensure_gallery_synced()
    with _GALLERY_LOCK:
        m = gallery_matcher()
        dup = find_duplicate_owner(template, m, _GALLERY_OWNER, exclude_user=exclude_user)
    if not dup:
        return None
    conn = get_db(readonly=True)
    try:
        c = conn.cursor()
        c.execute("SELECT name FROM users WHERE id=?", (dup["user_id"],))
        row = c.fetchone()
    finally:
        conn.close()
    who = row["name"] if row else f"id={dup['user_id']}"
    return jsonify({
        "ok": False,
        "error": (f"Этот палец уже зарегистрирован: «{who}» (сходство {dup['score']}). "
                  f"Один палец нельзя записать на двух людей."),
        "duplicate_user_id": dup["user_id"],
    }), 409


def _session_samples(row) -> list[str]:
    """Сканы сессии регистрации/замены (строки хранения шаблонов ZK)."""
    try:
        samples = json.loads(decrypt_data(row["samples_json"])) if row["samples_json"] else []
    except Exception:
        samples = []
    return [x for x in samples if isinstance(x, str) and template_from_store(x)]


def _min_pair(samples: list[str], template: bytes) -> int:
    """Наименьшее сходство нового скана с уже принятыми (все должны быть одним пальцем)."""
    return min((match_pair(template_from_store(x), template) for x in samples), default=0)


def _insert_template(c, uid: int, template: bytes, source: str, now: str) -> int:
    digest = hashlib.sha256(template + uuid.uuid4().bytes).hexdigest()
    c.execute(
        """INSERT INTO fingerprints
           (user_id,fingerprint_hash,feature_vector,minutiae_count,registered_at,source,hits,version)
           VALUES (?,?,?,?,?,?,0,?)""",
        (uid, digest, encrypt_data(template_to_store(template)), len(template), now, source,
         FEATURE_VERSION),
    )
    return c.lastrowid


def _insert_enroll_templates(c, uid: int, samples: list[str], now: str) -> int:
    """Шаблоны регистрации: склейка 3 сканов (как в демо ZK) + сами сканы."""
    tpls = [template_from_store(x) for x in samples]
    rows = []
    if len(tpls) >= 3:
        merged = zk_sdk.matcher().merge(*tpls[:3])
        if merged:
            rows.append(merged)
    rows += tpls
    for t in rows:
        _insert_template(c, uid, t, "enroll", now)
    return len(rows)


def _ensure_column(c, table, name, spec):
    c.execute(f"PRAGMA table_info({table})")
    if name not in [r[1] for r in c.fetchall()]:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {spec}")


def _ensure_default_admin(conn) -> None:
    """Создать администратора по умолчанию, если в базе ещё нет ни одного администратора."""
    c = conn.cursor()
    c.execute("SELECT EXISTS(SELECT 1 FROM users WHERE username=? OR role='admin')",
              (DEFAULT_ADMIN_USER,))
    if not c.fetchone()[0]:
        now = datetime.now().isoformat()
        c.execute(
            """INSERT INTO users (name, role, department, email, phone, address, created_at,
               username, password_hash, must_change_password)
               VALUES (?,?,?,?,?,?,?,?,?,1)""",
            ("Администратор системы", "admin", "ИТ", "", "", "", now,
             DEFAULT_ADMIN_USER, generate_password_hash(DEFAULT_ADMIN_PASS))
        )
        print(f"[AUTH] Создан первый администратор: логин «{DEFAULT_ADMIN_USER}», "
              f"временный пароль «{DEFAULT_ADMIN_PASS}» — смените после входа.")


def init_database():
    conn = get_db()
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL")   # постоянная настройка файла базы
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        role TEXT DEFAULT 'student',
        department TEXT DEFAULT '',
        email TEXT DEFAULT '',
        phone TEXT DEFAULT '',
        address TEXT DEFAULT '',
        created_at TEXT NOT NULL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS fingerprints (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        fingerprint_hash TEXT NOT NULL UNIQUE,
        feature_vector TEXT,
        minutiae_count INTEGER,
        registered_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE)""")
    c.execute("""CREATE TABLE IF NOT EXISTS access_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        status TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        details TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id))""")
    c.execute("""CREATE TABLE IF NOT EXISTS enroll_sessions (
        session_id TEXT PRIMARY KEY,
        feature_vector TEXT NOT NULL,
        fingerprint_hash TEXT NOT NULL,
        created_at TEXT NOT NULL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        actor TEXT DEFAULT 'system',
        target_id INTEGER,
        details TEXT,
        timestamp TEXT NOT NULL)""")
    _ensure_column(c, "users", "username", "TEXT")
    _ensure_column(c, "users", "password_hash", "TEXT")
    _ensure_column(c, "users", "must_change_password", "INTEGER DEFAULT 0")
    _ensure_column(c, "enroll_sessions", "verified", "INTEGER DEFAULT 0")
    _ensure_column(c, "enroll_sessions", "samples_json", "TEXT")  # список векторов (encrypted JSON)
    _ensure_column(c, "enroll_sessions", "target_user_id", "INTEGER")  # замена отпечатка у этого id
    # Самообучение: 'enroll' — шаблон регистрации, 'learned' — добавлен при проходе
    _ensure_column(c, "fingerprints", "source", "TEXT DEFAULT 'enroll'")
    _ensure_column(c, "fingerprints", "hits", "INTEGER DEFAULT 0")
    _ensure_column(c, "fingerprints", "last_matched", "TEXT")
    # 4 — старый матчер (до 2026-10-12), 5 — алгоритм ZK. Старые в поиск не попадают.
    _ensure_column(c, "fingerprints", "version", "INTEGER DEFAULT 4")
    try:
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username)")
    except sqlite3.OperationalError:
        pass
    # Индексы для быстрых выборок, статистики и фильтрации журнала
    c.execute("CREATE INDEX IF NOT EXISTS idx_users_role ON users(role)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_fp_user ON fingerprints(user_id, source)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_fp_version ON fingerprints(version)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_fp_ver_cover ON fingerprints(version, id, user_id, fingerprint_hash)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_fp_ver_src ON fingerprints(version, source)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_log_time ON access_log(timestamp)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_log_status ON access_log(status)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_log_user ON access_log(user_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_log_user_time ON access_log(user_id, timestamp DESC)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_enroll_created ON enroll_sessions(created_at)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_log(timestamp)")
    _ensure_default_admin(conn)
    conn.commit()
    conn.close()
    _migrate_encrypt_existing()
    cleanup_expired_sessions()


def _migrate_encrypt_existing():
    conn = get_db()
    c = conn.cursor()
    updated = 0
    c.execute(
        "SELECT id, feature_vector FROM fingerprints "
        "WHERE feature_vector IS NOT NULL AND feature_vector != '' "
        "AND feature_vector NOT LIKE 'gAAAAA%'"
    )
    for row in c.fetchall():
        fv = row["feature_vector"]
        if fv and not is_encrypted(fv):
            c.execute("UPDATE fingerprints SET feature_vector=? WHERE id=?",
                      (encrypt_data(fv), row["id"]))
            updated += 1
    if updated:
        conn.commit()
    conn.close()


def audit(action: str, actor: str = "system", target_id: int = None, details: str = "", conn=None):
    if conn is not None:
        conn.execute(
            "INSERT INTO audit_log (action, actor, target_id, details, timestamp) VALUES (?,?,?,?,?)",
            (action, actor, target_id, details, datetime.now().isoformat())
        )
        return
    own = get_db()
    try:
        own.execute(
            "INSERT INTO audit_log (action, actor, target_id, details, timestamp) VALUES (?,?,?,?,?)",
            (action, actor, target_id, details, datetime.now().isoformat())
        )
        own.commit()
    finally:
        own.close()


def cleanup_expired_sessions() -> int:
    cutoff = (datetime.now() - timedelta(minutes=ENROLL_SESSION_TTL_MINUTES)).isoformat()
    conn = get_db()
    try:
        c = conn.cursor()
        c.execute("DELETE FROM enroll_sessions WHERE created_at < ?", (cutoff,))
        deleted = c.rowcount
        if deleted:
            audit("cleanup_sessions", details=f"Удалено просроченных сессий: {deleted}", conn=conn)
        conn.commit()
        return deleted
    finally:
        conn.close()


def create_backup(prefix: str = "fingerprints") -> str:
    """Согласованная копия БД в backups/. Ротация (10 шт.) — только для обычных бэкапов;
    снимки перед сбросом базы (prefix='reset_fingerprints') не удаляются."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"{prefix}_{ts}.db"
    n = 1
    while dest.exists():
        n += 1
        dest = BACKUP_DIR / f"{prefix}_{ts}_{n}.db"
    conn = get_db(readonly=True)
    try:
        out = sqlite3.connect(str(dest))
        try:
            conn._conn.backup(out, pages=100)   # порционно: не мешает параллельному чтению/записи
        finally:
            out.close()
    finally:
        conn.close()
    backups = sorted(BACKUP_DIR.glob("fingerprints_*.db"), reverse=True)
    for old in backups[10:]:
        try:
            old.unlink()
        except Exception:
            pass
    audit("backup", details=f"Создан бэкап: {dest.name}")
    return str(dest)


def _agent_key_ok() -> bool:
    key = request.headers.get("X-Api-Key") or request.headers.get("Authorization", "").replace("Bearer ", "")
    return bool(key) and secrets.compare_digest(key, AGENT_API_KEY)


def current_actor() -> dict | None:
    """Вошедший пользователь. Читается из базы один раз за запрос (раньше — 2–4 раза)."""
    uid = session.get("user_id")
    if not uid:
        return None
    if "actor" in g and g.actor_uid == uid:
        return g.actor
    conn = get_db(readonly=True); c = conn.cursor()
    c.execute("SELECT id, name, role, username, must_change_password FROM users WHERE id=?", (uid,))
    row = c.fetchone()
    conn.close()
    g.actor, g.actor_uid = (dict(row) if row else None), uid
    return g.actor


def json_body() -> dict:
    """Тело запроса как JSON; при другом Content-Type — пустой dict, а не ошибка 415."""
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def actor_name() -> str:
    u = current_actor()
    if u:
        return u.get("username") or u.get("name") or "web"
    if _agent_key_ok():
        return "agent"
    return "anonymous"


def _deny(msg, code=403):
    return jsonify({"error": msg}), code


def require_privileged(allow_agent=True):
    if allow_agent and _agent_key_ok():
        return None
    u = current_actor()
    if not u:
        return _deny("Нужна авторизация", 401)
    if u["role"] not in PRIVILEGED_ROLES:
        return _deny("Недостаточно прав. Регистрацию проводит администратор или оператор.")
    if u.get("must_change_password"):
        return _deny("Смените временный пароль перед работой", 403)
    return None


def require_admin():
    u = current_actor()
    if not u:
        return _deny("Нужна авторизация", 401)
    if u["role"] != "admin":
        return _deny("Только администратор")
    if u.get("must_change_password"):
        return _deny("Смените временный пароль перед работой", 403)
    return None


def can_assign_role(role: str, conn=None, check_admin_limit: bool = True) -> bool:
    if role not in ROLES:
        return False
    u = current_actor()
    if _agent_key_ok():
        if check_admin_limit and role == "admin" and count_admins(conn) >= MAX_ADMINS:
            return False
        return True
    if not u:
        return False
    if role in PRIVILEGED_ROLES and u["role"] != "admin":
        return False
    if check_admin_limit and role == "admin" and count_admins(conn) >= MAX_ADMINS:
        return False
    return u["role"] in PRIVILEGED_ROLES


# Защита от подбора пароля: после LOGIN_MAX_FAILS ошибок подряд (логин + адрес)
# вход блокируется на LOGIN_LOCK_SEC секунд
LOGIN_MAX_FAILS = 5
LOGIN_LOCK_SEC = 300
_LOGIN_FAILS: dict[tuple, list] = {}
_LOGIN_LOCK = threading.Lock()


def _login_key(username: str) -> tuple:
    return (username.lower(), request.remote_addr or "")


def _prune_login_fails_locked(now: float) -> None:
    stale = [k for k, v in _LOGIN_FAILS.items() if now - v[1] > LOGIN_LOCK_SEC]
    for k in stale:
        del _LOGIN_FAILS[k]


def _login_locked_for(username: str) -> int:
    now = time.time()
    with _LOGIN_LOCK:
        _prune_login_fails_locked(now)
        rec = _LOGIN_FAILS.get(_login_key(username))
        if rec and rec[0] >= LOGIN_MAX_FAILS:
            left = int(rec[1] + LOGIN_LOCK_SEC - now)
            if left > 0:
                return left
            _LOGIN_FAILS.pop(_login_key(username), None)
    return 0


def _login_failed(username: str):
    now = time.time()
    with _LOGIN_LOCK:
        _prune_login_fails_locked(now)
        key = _login_key(username)
        rec = _LOGIN_FAILS.get(key)
        if not rec or now - rec[1] > LOGIN_LOCK_SEC:
            _LOGIN_FAILS[key] = [1, now]
        else:
            rec[0] += 1
            rec[1] = now


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    d = json_body()
    username = (d.get("username") or "").strip()
    password = d.get("password") or ""
    if not username or not password:
        return _deny("Укажите логин и пароль", 400)
    left = _login_locked_for(username)
    if left:
        return _deny(f"Слишком много неудачных попыток. Повторите через {left // 60 + 1} мин.", 429)
    conn = get_db(readonly=True); c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    if not row or not row["password_hash"] or not check_password_hash(row["password_hash"], password):
        _login_failed(username)
        audit("login_fail", actor=username)
        return _deny("Неверный логин или пароль", 401)
    with _LOGIN_LOCK:
        _LOGIN_FAILS.pop(_login_key(username), None)
    if row["role"] not in PRIVILEGED_ROLES:
        return _deny("У этой учётной записи нет доступа к панели", 403)
    session.clear()
    session.permanent = True
    session["user_id"] = row["id"]
    audit("login", actor=username, target_id=row["id"])
    return jsonify({
        "status": "ok",
        "user": {
            "id": row["id"],
            "name": row["name"],
            "role": row["role"],
            "username": row["username"],
            "must_change_password": bool(row["must_change_password"]),
        }
    })


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    audit("logout", actor=actor_name())
    session.clear()
    return jsonify({"status": "ok"})


@app.route("/api/auth/me")
def api_me():
    u = current_actor()
    if not u:
        return jsonify({"user": None})
    return jsonify({
        "user": {
            "id": u["id"],
            "name": u["name"],
            "role": u["role"],
            "username": u["username"],
            "must_change_password": bool(u["must_change_password"]),
        }
    })


@app.route("/api/auth/change-password", methods=["POST"])
def api_change_password():
    u = current_actor()
    if not u:
        return _deny("Нужна авторизация", 401)
    d = json_body()
    old = d.get("old_password") or ""
    new = d.get("new_password") or ""
    if len(new) < 8:
        return _deny("Новый пароль не короче 8 символов", 400)
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE id=?", (u["id"],))
    row = c.fetchone()
    if not row or not check_password_hash(row["password_hash"], old):
        conn.close()
        return _deny("Текущий пароль неверен", 400)
    c.execute("UPDATE users SET password_hash=?, must_change_password=0 WHERE id=?",
              (generate_password_hash(new), u["id"]))
    audit("password_change", actor=actor_name(), target_id=u["id"], conn=conn)
    conn.commit(); conn.close()
    return jsonify({"status": "ok"})


@app.route("/api/scanner/capture", methods=["POST"])
def api_scanner_capture():
    data = json_body()
    purpose = data.get("purpose", "auth")
    if purpose != "auth":
        err = require_privileged()
        if err:
            return err
    elif _capture_rate_limited(request.remote_addr or ""):
        return jsonify({"error": "Слишком много запросов к сканеру. Подождите минуту."}), 429
    if AUTOSCAN.running:
        return jsonify({"error": "Сканер работает в автономном режиме. "
                                 "Остановите его, чтобы сканировать вручную."}), 409
    reuse = data.get("reuse_capture_id")
    try:
        img, seed, source, tpl = web_scan_image(reuse)
    except ScannerBusy as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    cid = store_capture(img, seed, source, tpl)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    preview = ""
    if ok:
        preview = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify({
        "capture_id": cid,
        "source": source,
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "preview": preview,
        "message": "Скан получен" + (" (ДЕМО-режим FP_MODE=mock, не настоящий палец)" if source == "mock" else ""),
    })


def _inclusive_end(value: str) -> str:
    """Граница «по» включительно: в базе время с секундами (2026-10-08T12:00:35.123),
    а фильтр приходит с точностью до минуты или дня — добираем до конца периода."""
    value = value.strip()
    if len(value) == 10:            # 2026-10-08
        return value + "T23:59:59.999999"
    if len(value) == 16:            # 2026-10-08T12:00 (datetime-local)
        return value + ":59.999999"
    if len(value) == 19:            # 2026-10-08T12:00:35
        return value + ".999999"
    return value


@app.route("/api/logs")
def get_logs():
    err = require_privileged()
    if err:
        return err
    search    = request.args.get("search", "").strip()
    date_from = request.args.get("from", "")
    date_to   = request.args.get("to", "")
    conn = get_db(readonly=True); c = conn.cursor()
    p = []
    where = ["1=1"]
    if search:
        q_low = search.casefold()
        c.execute("SELECT id, name FROM users")
        matched_ids = [r["id"] for r in c.fetchall() if q_low in (r["name"] or "").casefold()]
        if not matched_ids:
            conn.close()
            return jsonify([])
        where.append(f"al.user_id IN ({','.join('?' * len(matched_ids))})")
        p.extend(matched_ids)
    if date_from:
        where.append("al.timestamp >= ?"); p.append(date_from)
    if date_to:
        where.append("al.timestamp <= ?"); p.append(_inclusive_end(date_to))
    q = f"""SELECT al.id, u.name AS fio, u.department,
                   al.status AS activation_type,
                   al.timestamp AS activation_time,
                   al.details, u.id AS user_id
            FROM access_log al LEFT JOIN users u ON al.user_id = u.id
            WHERE {' AND '.join(where)}
            ORDER BY al.timestamp DESC LIMIT 200"""
    c.execute(q, p)
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/users")
def get_users():
    err = require_privileged()
    if err:
        return err
    conn = get_db(readonly=True); c = conn.cursor()
    c.execute("""
        SELECT u.id, u.name, u.role, u.department, u.email, u.phone, u.address, u.created_at,
               u.username,
               COALESCE(f.fp_count, 0) AS fp_count,
               COALESCE(f.learned_count, 0) AS learned_count,
               COALESCE(f.legacy_count, 0) AS legacy_count
        FROM users u
        LEFT JOIN (SELECT user_id, SUM(version = ?) AS fp_count,
                          SUM(source = 'learned' AND version = ?) AS learned_count,
                          SUM(version < ?) AS legacy_count
                   FROM fingerprints GROUP BY user_id) f ON f.user_id = u.id
        ORDER BY u.name""", (FEATURE_VERSION, FEATURE_VERSION, FEATURE_VERSION))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/users/<int:uid>", methods=["GET"])
def get_user(uid):
    err = require_privileged()
    if err:
        return err
    conn = get_db(readonly=True); c = conn.cursor()
    c.execute("SELECT id, name, role, department, email, phone, address, created_at, username FROM users WHERE id=?", (uid,))
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    user = dict(row)
    if request.args.get("brief") != "1":
        c.execute("SELECT id, minutiae_count, registered_at, source, hits, last_matched "
                  "FROM fingerprints WHERE user_id=?", (uid,))
        user["fingerprints"] = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(user)


@app.route("/api/users/<int:uid>", methods=["PUT"])
def update_user(uid):
    err = require_privileged()
    if err:
        return err
    d = json_body()
    actor = current_actor()   # до get_db(): current_actor сам открывает базу
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT * FROM users WHERE id=?", (uid,))
    existing = c.fetchone()
    if not existing:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    if actor and actor["role"] != "admin" and existing["role"] in PRIVILEGED_ROLES:
        conn.close()
        return _deny("Оператор не может менять учётные записи администраторов и операторов")

    # Частичное обновление: чего нет в запросе — остаётся как было (раньше обнулялось)
    fields = {k: existing[k] for k in ("name", "role", "department", "email", "phone", "address")}
    for k in fields:
        if k in d and d[k] is not None:
            fields[k] = str(d[k]).strip() if k == "name" else d[k]
    if not fields["name"]:
        conn.close()
        return jsonify({"error": "ФИО обязательно"}), 400
    role, old_role = fields["role"], existing["role"]
    if role not in ROLES:
        conn.close()
        return jsonify({"error": f"Роль должна быть одной из: {', '.join(ROLES)}"}), 400
    if role != old_role:
        # Лимит админов проверяем только при смене роли (раньше мешал править анкету админа)
        if not can_assign_role(role, conn=conn):
            conn.close()
            if role == "admin":
                return _deny(f"В системе уже {MAX_ADMINS} администратора")
            return _deny("Назначать администратора/оператора может только администратор")
        if old_role == "admin" and count_admins(conn) <= 1:
            conn.close()
            return _deny("Нельзя понизить последнего администратора — иначе в панель никто не войдёт")
        if role in PRIVILEGED_ROLES and not existing["username"]:
            conn.close()
            return jsonify({"error": "У этого человека нет логина для панели. Оператора или "
                                     "администратора создайте через регистрацию (с логином и паролем)."}), 400
    c.execute(
        "UPDATE users SET name=?,role=?,department=?,email=?,phone=?,address=? WHERE id=?",
        (fields["name"], role, fields["department"], fields["email"], fields["phone"],
         fields["address"], uid),
    )
    audit("user_update", actor=actor_name(), target_id=uid, details=fields["name"], conn=conn)
    conn.commit(); conn.close()
    return jsonify({"status": "ok"})


@app.route("/api/users/<int:uid>", methods=["DELETE"])
def delete_user(uid):
    err = require_privileged()
    if err:
        return err
    actor = current_actor()
    if actor and actor["id"] == uid:
        return _deny("Нельзя удалить собственную учётную запись")
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT name, role FROM users WHERE id=?", (uid,))
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    if actor and actor["role"] != "admin" and row["role"] in PRIVILEGED_ROLES:
        conn.close()
        return _deny("Оператор не может удалять администраторов и операторов")
    name = row["name"]
    c.execute("UPDATE access_log SET user_id=NULL WHERE user_id=?", (uid,))
    c.execute("DELETE FROM fingerprints WHERE user_id=?", (uid,))
    c.execute("DELETE FROM users WHERE id=?", (uid,))
    audit("user_delete", actor=actor_name(), target_id=uid, details=name, conn=conn)
    conn.commit(); conn.close()
    _mark_gallery_dirty()
    return jsonify({"status": "deleted"})


@app.route("/api/roles")
def get_roles():
    u = current_actor()
    roles = [{"value": val, "label": lbl} for val, lbl in ROLE_LABELS]
    if not u or u["role"] != "admin":
        roles = [r for r in roles if r["value"] not in PRIVILEGED_ROLES]
    elif count_admins() >= MAX_ADMINS:
        roles = [r for r in roles if r["value"] != "admin"]
    return jsonify(roles)


def _session_cutoff() -> str:
    return (datetime.now() - timedelta(minutes=ENROLL_SESSION_TTL_MINUTES)).isoformat()


@app.route("/api/fingerprint/enroll/start", methods=["POST"])
def enroll_start():
    err = require_privileged()
    if err:
        return err
    cleanup_expired_sessions()
    try:
        fp = load_fp_from_payload()
    except zk_sdk.ZKUnavailable:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Похожий палец уже есть у другого человека — регистрировать нельзя (вне блокировки БД)
    dup = duplicate_error(fp["template"])
    if dup:
        return dup

    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    samples = [fp["feature_vector"]]
    enc_samples = encrypt_data(json.dumps(samples))
    conn = get_db(); c = conn.cursor()
    c.execute(
        """INSERT INTO enroll_sessions
           (session_id, feature_vector, fingerprint_hash, created_at, verified, samples_json)
           VALUES (?,?,?,?,0,?)""",
        (session_id, "", "", now, enc_samples)
    )
    audit("enroll_start", actor=actor_name(),
          details=f"session={session_id[:8]}… шаблон {len(fp['template'])} байт", conn=conn)
    conn.commit(); conn.close()
    remaining = ENROLL_SAMPLES - 1
    return jsonify({
        "status": "awaiting_samples",
        "session_id": session_id,
        "samples_done": 1,
        "samples_needed": ENROLL_SAMPLES,
        "message": f"Скан 1/{ENROLL_SAMPLES} принят. Приложите тот же палец ещё {remaining} раз(а)."
    })


@app.route("/api/fingerprint/enroll/verify", methods=["POST"])
def enroll_verify():
    """Добавляет очередной скан в сессию. Нужно ENROLL_SAMPLES согласованных сканов."""
    err = require_privileged()
    if err:
        return err
    session_id = request.form.get("session_id") or json_body().get("session_id")
    if not session_id:
        return jsonify({"error": "Нужен session_id"}), 400
    try:
        fp2 = load_fp_from_payload()
    except zk_sdk.ZKUnavailable:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Каждый скан сверяем с базой вне блокировки БД
    dup = duplicate_error(fp2["template"])
    if dup:
        return dup

    conn = get_db(); c = conn.cursor()
    c.execute(
        "SELECT samples_json FROM enroll_sessions "
        "WHERE session_id=? AND target_user_id IS NULL AND created_at >= ?",
        (session_id, _session_cutoff()),
    )
    row = c.fetchone()
    samples = _session_samples(row) if row else []
    if not samples:
        conn.close()
        return jsonify({"error": "Сессия регистрации не найдена или истекла."}), 404

    # Новый скан должен быть тем же пальцем, что и КАЖДЫЙ уже принятый
    min_sim = _min_pair(samples, fp2["template"])
    if min_sim < ENROLL_PAIR_THRESHOLD:
        conn.close()
        return jsonify({
            "ok": False,
            "error": (
                f"Скан не совпал с предыдущими (сходство {min_sim} < {ENROLL_PAIR_THRESHOLD}). "
                f"Приложите тот же палец."
            ),
            "similarity": min_sim,
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
        }), 400

    samples.append(fp2["feature_vector"])
    done = len(samples) >= ENROLL_SAMPLES
    enc_samples = encrypt_data(json.dumps(samples))
    c.execute(
        "UPDATE enroll_sessions SET samples_json=? WHERE session_id=?",
        (enc_samples, session_id),
    )
    conn.commit(); conn.close()

    if not done:
        return jsonify({
            "ok": True,
            "complete": False,
            "similarity": min_sim,
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан {len(samples)}/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })
    return jsonify({
        "ok": True,
        "complete": True,
        "similarity": min_sim,
        "samples_done": len(samples),
        "samples_needed": ENROLL_SAMPLES,
        "message": f"Все {ENROLL_SAMPLES} скана согласованы. Можно подтвердить регистрацию.",
    })


@app.route("/api/fingerprint/enroll/confirm", methods=["POST"])
def enroll_confirm():
    err = require_privileged()
    if err:
        return err
    src = request.form if (request.form.get("session_id") or request.form.get("name")) else json_body()
    session_id = src.get("session_id")
    user_data = {
        "name":       (src.get("name") or "").strip(),
        "role":       src.get("role") or "student",
        "department": src.get("department") or "",
        "email":      src.get("email") or "",
        "phone":      src.get("phone") or "",
        "address":    src.get("address") or "",
        "username":   (src.get("username") or "").strip(),
        "password":   src.get("password") or "",
    }

    if not session_id:
        return jsonify({"error": "Нужен session_id"}), 400
    if not user_data["name"]:
        return jsonify({"error": "ФИО обязательно"}), 400
    if user_data["role"] not in ROLES:
        user_data["role"] = "student"
    if not can_assign_role(user_data["role"], check_admin_limit=False):
        return _deny("Назначать оператора/администратора может только администратор")

    conn = get_db(); c = conn.cursor()
    c.execute(
        "SELECT samples_json FROM enroll_sessions "
        "WHERE session_id=? AND target_user_id IS NULL AND created_at >= ?",
        (session_id, _session_cutoff()),
    )
    row = c.fetchone()
    samples = _session_samples(row) if row else []
    if not samples:
        conn.close()
        return jsonify({"error": "Сессия регистрации не найдена или истекла."}), 404
    if len(samples) < ENROLL_SAMPLES:
        conn.close()
        return jsonify({
            "error": (f"Нужно {ENROLL_SAMPLES} согласованных скана одного пальца перед сохранением "
                      f"(сейчас {len(samples)})."),
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
        }), 400

    if user_data["role"] == "admin" and count_admins(conn) >= MAX_ADMINS:
        conn.close()
        return jsonify({"error": f"В системе уже {MAX_ADMINS} администратора — больше создать нельзя"}), 403

    if user_data["role"] in PRIVILEGED_ROLES:
        if not user_data["username"]:
            conn.close()
            return jsonify({"error": "Для оператора и администратора нужен логин"}), 400
        c.execute("SELECT id FROM users WHERE username=?", (user_data["username"],))
        if c.fetchone():
            conn.close()
            return jsonify({"error": "Такой логин уже занят"}), 409
        # Для администратора пароль обязателен (не временный «вслепую»)
        if user_data["role"] == "admin":
            if not user_data["password"] or len(user_data["password"]) < 8:
                conn.close()
                return jsonify({"error": "Для администратора задайте пароль не короче 8 символов"}), 400
            temp_pass = user_data["password"]
            must_change = 0
        else:
            temp_pass = user_data["password"] or secrets.token_urlsafe(8)
            if len(temp_pass) < 8:
                conn.close()
                return jsonify({"error": "Пароль не короче 8 символов"}), 400
            must_change = 0 if user_data["password"] else 1
        pwd_hash = generate_password_hash(temp_pass)
    else:
        temp_pass = None
        pwd_hash = None
        must_change = 0
        user_data["username"] = None

    now = datetime.now().isoformat()
    try:
        c.execute(
            """INSERT INTO users (name,role,department,email,phone,address,created_at,username,password_hash,must_change_password)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (user_data["name"], user_data["role"], user_data["department"],
             user_data["email"], user_data["phone"], user_data["address"], now,
             user_data["username"], pwd_hash, must_change)
        )
    except sqlite3.IntegrityError:
        conn.rollback(); conn.close()
        return jsonify({"error": "Такой логин уже занят"}), 409
    uid = c.lastrowid
    # Склейка 3 сканов (как в демо ZK) + сами сканы: поиск берёт лучший
    n_tpl = _insert_enroll_templates(c, uid, samples, now)
    c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
    audit("enroll_confirm", actor=actor_name(),
          target_id=uid, details=f"{user_data['name']} ({user_data['role']}) templates={n_tpl}", conn=conn)
    conn.commit(); conn.close()
    _mark_gallery_dirty()

    result = {
        "status": "registered",
        "ok": True,
        "user_id": uid,
        "name": user_data["name"],
        "role": user_data["role"],
        "templates": n_tpl,
        "message": f"Регистрация успешна. Сохранено шаблонов: {n_tpl}.",
    }
    if temp_pass and must_change:
        result["temp_password"] = temp_pass
        result["username"] = user_data["username"]
        result["message"] += f" Временный пароль для {user_data['username']}: {temp_pass}"
    return jsonify(result)


@app.route("/api/fingerprint/enroll/cancel", methods=["POST"])
def enroll_cancel():
    err = require_privileged()
    if err:
        return err
    data = json_body()
    session_id = data.get("session_id")
    if session_id:
        conn = get_db(); c = conn.cursor()
        c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
        audit("enroll_cancel", actor=actor_name(), details=f"session={session_id[:8]}…", conn=conn)
        conn.commit(); conn.close()
    return jsonify({"status": "cancelled"})


@app.route("/api/users/<int:uid>/fingerprint", methods=["POST"])
def add_fingerprint_to_user(uid):
    """Замена отпечатка: те же 3 согласованных скана, что и при регистрации.

    Первый запрос (без session_id) открывает сессию замены, следующие добавляют сканы.
    После ENROLL_SAMPLES сканов старые шаблоны (вместе с выученными) заменяются новыми.
    """
    err = require_privileged()
    if err:
        return err
    cleanup_expired_sessions()
    try:
        fp = load_fp_from_payload()
        session_id = request.form.get("session_id") or json_body().get("session_id")
    except zk_sdk.ZKUnavailable:
        raise
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    dup = duplicate_error(fp["template"], exclude_user=uid)
    if dup:
        return dup

    actor = current_actor()
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id, name, role FROM users WHERE id=?", (uid,))
    user = c.fetchone()
    if not user:
        conn.close()
        return jsonify({"error": "Пользователь не найден"}), 404
    if actor and actor["role"] != "admin" and user["role"] in PRIVILEGED_ROLES:
        conn.close()
        return _deny("Оператор не может менять отпечаток администратора или оператора")

    now = datetime.now().isoformat()
    if not session_id:
        session_id = str(uuid.uuid4())
        c.execute(
            """INSERT INTO enroll_sessions
               (session_id, feature_vector, fingerprint_hash, created_at, verified, samples_json, target_user_id)
               VALUES (?,?,?,?,0,?,?)""",
            (session_id, "", "", now, encrypt_data(json.dumps([fp["feature_vector"]])), uid),
        )
        conn.commit(); conn.close()
        return jsonify({
            "status": "awaiting_samples",
            "session_id": session_id,
            "samples_done": 1,
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан 1/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })

    c.execute(
        "SELECT samples_json FROM enroll_sessions "
        "WHERE session_id=? AND target_user_id=? AND created_at >= ?",
        (session_id, uid, _session_cutoff()),
    )
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Сессия замены не найдена или истекла. Начните заново."}), 404
    samples = _session_samples(row)
    min_sim = _min_pair(samples, fp["template"])
    if min_sim < ENROLL_PAIR_THRESHOLD:
        conn.close()
        return jsonify({
            "error": (f"Скан не совпал с предыдущими (сходство {min_sim} < {ENROLL_PAIR_THRESHOLD}). "
                      f"Приложите тот же палец."),
            "similarity": min_sim,
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
        }), 400
    samples.append(fp["feature_vector"])
    if len(samples) < ENROLL_SAMPLES:
        c.execute("UPDATE enroll_sessions SET samples_json=? WHERE session_id=?",
                  (encrypt_data(json.dumps(samples)), session_id))
        conn.commit(); conn.close()
        return jsonify({
            "status": "awaiting_samples",
            "session_id": session_id,
            "similarity": min_sim,
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан {len(samples)}/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })

    # Все сканы согласованы — заменяем шаблоны (выученные тоже: они от старого пальца)
    c.execute("DELETE FROM fingerprints WHERE user_id=?", (uid,))
    n_tpl = _insert_enroll_templates(c, uid, samples, now)
    c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
    audit("fp_replace", actor=actor_name(), target_id=uid,
          details=f"{user['name']}: шаблонов {n_tpl}, мин. сходство {min_sim}", conn=conn)
    conn.commit(); conn.close()
    _mark_gallery_dirty()
    return jsonify({
        "status": "fingerprint_added",
        "user_id": uid,
        "templates": n_tpl,
        "similarity": min_sim,
        "message": f"Отпечаток заменён: сохранено шаблонов {n_tpl}.",
    })


@app.route("/api/users/<int:uid>/learned", methods=["DELETE"])
def reset_learned(uid):
    """Сбросить выученные шаблоны пользователя (шаблоны регистрации остаются)."""
    err = require_privileged()
    if err:
        return err
    actor = current_actor()
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT role FROM users WHERE id=?", (uid,))
    target = c.fetchone()
    if not target:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    if actor and actor["role"] != "admin" and target["role"] in PRIVILEGED_ROLES:
        conn.close()
        return _deny("Оператор не может менять обучение администратора или оператора")
    c.execute("DELETE FROM fingerprints WHERE user_id=? AND source='learned'", (uid,))
    deleted = c.rowcount
    audit("fp_learn_reset", actor=actor_name(), target_id=uid, details=f"удалено={deleted}", conn=conn)
    conn.commit(); conn.close()
    if deleted:
        _mark_gallery_dirty()
    return jsonify({"status": "ok", "deleted": deleted})


# Недавние неудачные попытки: если следом тот же человек проходит, неудачный
# скан тоже запоминается — так база учится на «трудных» прикладываниях.
_RECENT_DENIES: list[dict] = []
_DENY_LOCK = threading.Lock()


def _remember_deny(template: bytes):
    """Неудачная попытка — кандидат на обучение, если следом пройдёт тот же палец."""
    now = time.time()
    with _DENY_LOCK:
        _RECENT_DENIES[:] = [d for d in _RECENT_DENIES if now - d["ts"] <= RETRY_WINDOW_SEC]
        _RECENT_DENIES.append({"ts": now, "tpl": template})
        del _RECENT_DENIES[:-20]


def _take_retry_candidates(granted: bytes) -> list[bytes]:
    """Недавние неудачные сканы ТОГО ЖЕ пальца (уверенно совпадают с успешным)."""
    now = time.time()
    with _DENY_LOCK:
        fresh = [d for d in _RECENT_DENIES if now - d["ts"] <= RETRY_WINDOW_SEC]
        mine = [d for d in fresh if retry_learnable(d["tpl"], granted)]
        _RECENT_DENIES[:] = [d for d in fresh if d not in mine]
    return [d["tpl"] for d in sorted(mine, key=lambda d: -d["ts"])]


def _store_learned_batch(c, uid: int, templates: list[bytes], now: str) -> tuple[int, int]:
    """Добавляет выученные шаблоны одним проходом; при переполнении вытесняет самые бесполезные."""
    if not templates:
        return 0, 0
    new_ids = [_insert_template(c, uid, tpl, "learned", now) for tpl in templates]
    placeholders = ",".join("?" * len(new_ids))
    c.execute(
        f"SELECT id, hits, last_matched, registered_at FROM fingerprints "
        f"WHERE user_id=? AND source='learned' AND id NOT IN ({placeholders})",
        (uid, *new_ids),
    )
    learned = [dict(r) for r in c.fetchall()]
    victims = []
    while learned and len(learned) + len(new_ids) > MAX_LEARNED_TEMPLATES:
        victim = pick_template_to_evict(learned)
        victims.append(victim)
        learned = [t for t in learned if t["id"] != victim]
    if victims:
        v_ph = ",".join("?" * len(victims))
        c.execute(f"DELETE FROM fingerprints WHERE id IN ({v_ph})", victims)
    return len(new_ids), len(victims)


def _plan_self_learn(probe: bytes, decision: dict, user_templates: list[bytes],
                     matcher, owner: dict) -> list[bytes]:
    """Какие сканы добавить к шаблонам после успешного прохода (без обращения к базе)."""
    plan: list[bytes] = []
    known = list(user_templates)
    if learning_decision(probe, known, decision)["learn"]:
        plan.append(probe)
        known.append(probe)
    candidates = [tpl for tpl in _take_retry_candidates(probe)
                  if closest_score(tpl, known) < LEARN_DUP_SCORE]
    if candidates:
        uid = decision["user_id"]
        own = [f for f, u in owner.items() if u == uid]
        retries: list[bytes] = []
        with matcher.excluding(own):
            for tpl in candidates:
                if len(retries) >= RETRY_MAX_PER_PASS:
                    break
                if closest_score(tpl, known) >= LEARN_DUP_SCORE:
                    continue
                fid, score = matcher.identify(tpl)
                uid2 = owner.get(fid) if fid is not None else None
                if uid2 is not None and score >= MATCH_THRESHOLD:
                    continue
                retries.append(tpl)
                known.append(tpl)
        plan.extend(retries)
    return plan


@app.errorhandler(zk_sdk.ZKUnavailable)
def _on_zk_unavailable(e):
    return jsonify({"access": False, "error": str(e)}), 503


@app.route("/api/fingerprint/authenticate", methods=["POST"])
def api_authenticate():
    try:
        fp = load_fp_from_payload()
    except zk_sdk.ZKUnavailable:
        raise
    except ValueError as e:
        return jsonify({
            "access": False,
            "error": str(e),
            "similarity": 0,
        }), 400
    except Exception as e:
        return jsonify({
            "access": False,
            "error": f"Ошибка обработки отпечатка: {e}",
            "similarity": 0,
        }), 400
    return jsonify(authenticate_features(fp))


def authenticate_features(fp: dict) -> dict:
    """Проверка доступа + журнал + самообучение. Общая для API и автономного сканера.

    База блокируется только на запись результата; поиск ZK и планирование обучения
    идут без блокировки базы — параллельные запросы не ждут.
    """
    probe = fp["template"]
    ensure_gallery_synced()
    with _GALLERY_LOCK:
        m = gallery_matcher()
        decision = decide_access(probe, m, _GALLERY_OWNER)
        learn_plan = None
        if decision["access"] and SELF_LEARN:
            uid_ = decision["user_id"]
            user_tpls = [_GALLERY_TEMPLATES[f] for f, u in _GALLERY_OWNER.items() if u == uid_]
            learn_plan = _plan_self_learn(probe, decision, user_tpls, m, _GALLERY_OWNER)

    if decision["reason"] == "empty_gallery":
        conn = get_db(readonly=True)
        try:
            legacy = conn.execute("SELECT COUNT(*) FROM fingerprints WHERE version < ?",
                                  (FEATURE_VERSION,)).fetchone()[0]
        finally:
            conn.close()
        if legacy:
            decision["error"] = ("Отпечатки в базе сохранены старым алгоритмом — перерегистрируйте "
                                 "людей («Пользователи» → «Отпечаток»)")

    now = datetime.now().isoformat()
    learn_info = None
    conn = get_db(); c = conn.cursor()
    u = None
    if decision["access"]:
        c.execute("SELECT name, role, department FROM users WHERE id=?", (decision["user_id"],))
        u = c.fetchone()
        if u is None:   # человека удалили, пока шёл поиск
            decision = {**decision, "access": False, "user_id": None,
                        "error": "Пользователь удалён", "reason": "deleted"}
    if decision["access"]:
        uid = decision["user_id"]
        # Какой шаблон «пропустил» человека — нужно для вытеснения бесполезных
        if decision.get("template_id"):
            c.execute("UPDATE fingerprints SET hits=COALESCE(hits,0)+1, last_matched=? WHERE id=?",
                      (now, decision["template_id"]))
        if learn_plan:
            added, evicted = _store_learned_batch(c, uid, learn_plan, now)
            learn_info = {"added": added, "evicted": evicted}
        status = "ACCESS_GRANTED"
        result = {
            "access": True,
            "user_id": uid,
            "name": u["name"],
            "role": u["role"],
            "department": u["department"],
            "similarity": decision["score"],
        }
        details = f"{result['name']} (сходство {decision['score']})"
        if learn_info:
            result["learned"] = learn_info["added"]
            if learn_info["added"]:
                details += f" — база дообучена: +{learn_info['added']}"
    else:
        uid = None
        status = "ACCESS_DENIED"
        result = {
            "access": False,
            "error": decision["error"] or "Неизвестный отпечаток",
            "similarity": decision["score"],
            "threshold": MATCH_THRESHOLD,
        }
        details = result["error"]
        if decision.get("reason") == "ambiguous":
            # Имена — только в архив (он виден лишь персоналу), не в публичный ответ сканера
            c.execute("SELECT id, name FROM users WHERE id IN (?, ?)",
                      (decision.get("candidate_user_id"), decision.get("second_user_id")))
            names = {r["id"]: r["name"] for r in c.fetchall()}
            details += (f" [кандидаты: {names.get(decision.get('candidate_user_id'), '?')} "
                        f"{decision['score']} / {names.get(decision.get('second_user_id'), '?')} "
                        f"{decision.get('second_score', 0)}]")
        if SELF_LEARN:
            _remember_deny(probe)

    c.execute(
        "INSERT INTO access_log (user_id,status,timestamp,details) VALUES (?,?,?,?)",
        (uid, status, now, details),
    )
    if learn_info and learn_info["added"]:
        audit("fp_learn", target_id=uid,
              details=f"+{learn_info['added']} шаблон(ов), вытеснено {learn_info['evicted']}", conn=conn)
    conn.commit(); conn.close()
    if learn_info and learn_info["added"]:
        _mark_gallery_dirty()
    return result


class AutoScanner:
    """Автономный режим: сканер постоянно ждёт палец → проверка → снова ждёт.

    Работает фоновым потоком внутри сервера (как `agent_stfe200.py watch`).
    Пока он запущен, сканер занят — захват со страницы регистрации недоступен.
    Если режим был включён, после перезапуска сервера он включается снова.
    """

    FLAG = BASE_DIR / ".fp_autoscan"          # «был включён» — для автозапуска
    WAIT_SEC = 5.0                            # ожидание пальца за один цикл
    AFTER_SCAN_SEC = 1.5                      # пауза, чтобы человек убрал палец
    REOPEN_SEC = 5.0                          # повтор открытия при ошибке сканера

    def __init__(self):
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reset_state()

    def _reset_state(self):
        with self._state_lock:
            self.started_at = None
            self.started_by = None
            self.device = "не открыт"
            self.error = None
            self.granted = 0
            self.denied = 0
            self.events: list[dict] = []

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self, actor: str = "system") -> None:
        with self._lock:
            if self.running:
                return
            if os.environ.get("FP_MODE", "libzkfp").lower() == "mock":
                raise RuntimeError("Автономный режим работает только с USB-сканером (FP_MODE=mock)")
            self._reset_state()
            with self._state_lock:
                self.started_at = datetime.now().isoformat(timespec="seconds")
                self.started_by = actor
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="autoscan", daemon=True)
            self._thread.start()
            self.FLAG.write_text(actor, encoding="utf-8")
        audit("autoscan_start", actor=actor)

    def stop(self, actor: str = "system") -> None:
        with self._lock:
            self._stop.set()
            t = self._thread
            self.FLAG.unlink(missing_ok=True)
        if t:
            t.join(timeout=self.WAIT_SEC + 3)
        audit("autoscan_stop", actor=actor)

    def status(self) -> dict:
        with self._state_lock:
            return {
                "running": self.running,
                "started_at": self.started_at,
                "started_by": self.started_by,
                "device": self.device,
                "error": self.error,
                "granted": self.granted,
                "denied": self.denied,
                "events": list(self.events[:15]),
            }

    def _event(self, ok: bool, text: str, similarity=None):
        with self._state_lock:
            self.events.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "ok": ok, "text": text, "similarity": similarity,
            })
            del self.events[50:]

    def _run(self):
        from scanner import get_capture
        mode = os.environ.get("FP_MODE", "libzkfp")
        sensor = int(os.environ.get("FP_SENSOR_INDEX", "0"))
        while not self._stop.is_set():
            if not _SCANNER_LOCK.acquire(blocking=False):
                self._stop.wait(0.5)
                continue
            cap = None
            try:
                cap = get_capture(mode, timeout_sec=self.WAIT_SEC, sensor_index=sensor)
                cap.open()
                with self._state_lock:
                    self.device = "ожидает палец"
                    self.error = None
                while not self._stop.is_set():
                    try:
                        img, tpl = cap.capture_with_template(stop_event=self._stop)
                    except RuntimeError as e:
                        if self._stop.is_set() or "Остановлено" in str(e):
                            break
                        if "Таймаут" in str(e):
                            continue          # палец не приложили — ждём дальше
                        raise
                    self._handle(img, tpl)
                    self._stop.wait(self.AFTER_SCAN_SEC)
            except Exception as e:
                with self._state_lock:
                    self.device = "ошибка"
                    self.error = str(e).splitlines()[0]
                print(f"[autoscan] {e}")
                self._stop.wait(self.REOPEN_SEC)
            finally:
                if cap is not None:
                    try:
                        cap.close()
                    except Exception:
                        pass
                _SCANNER_LOCK.release()
        with self._state_lock:
            self.device = "остановлен"

    def _handle(self, img, tpl=None):
        try:
            self._check(img, tpl)
        except Exception as e:
            # Ошибка проверки не должна ни останавливать сканер, ни держать блокировку БД
            with self._state_lock:
                self.denied += 1
            self._event(False, f"Ошибка проверки: {e}")
            print(f"[autoscan] ошибка проверки: {e}")
        finally:
            release_thread_db()

    def _check(self, img, tpl=None):
        try:
            fp = process_image_array(img, tpl)
        except ValueError as e:
            with self._state_lock:
                self.denied += 1
            self._event(False, str(e))
            return
        r = authenticate_features(fp)
        if r["access"]:
            with self._state_lock:
                self.granted += 1
            text = f"{r['name']} ({ROLE_LABEL_RU.get(r['role'], r['role'])})"
            if r.get("learned"):
                text += f" · база дообучена +{r['learned']}"
            self._event(True, text, r["similarity"])
        else:
            with self._state_lock:
                self.denied += 1
            self._event(False, r["error"], r["similarity"])


AUTOSCAN = AutoScanner()


@app.route("/api/autoscan/status")
def autoscan_status():
    err = require_privileged()
    if err:
        return err
    return jsonify(AUTOSCAN.status())


@app.route("/api/autoscan/start", methods=["POST"])
def autoscan_start():
    err = require_privileged()
    if err:
        return err
    try:
        AUTOSCAN.start(actor_name())
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(AUTOSCAN.status())


@app.route("/api/autoscan/stop", methods=["POST"])
def autoscan_stop():
    err = require_privileged()
    if err:
        return err
    AUTOSCAN.stop(actor_name())
    return jsonify(AUTOSCAN.status())


@app.route("/api/stats")
def get_stats():
    err = require_privileged()
    if err:
        return err
    conn = get_db(readonly=True); c = conn.cursor()
    c.execute("""SELECT
        (SELECT COUNT(*) FROM users),
        (SELECT COUNT(*) FROM access_log WHERE status='ACCESS_GRANTED'),
        (SELECT COUNT(*) FROM access_log WHERE status='ACCESS_DENIED'),
        (SELECT COUNT(*) FROM fingerprints WHERE version = ?),
        (SELECT COUNT(*) FROM fingerprints WHERE source='learned' AND version = ?)""",
        (FEATURE_VERSION, FEATURE_VERSION))
    total, granted, denied, fp_cnt, learned = c.fetchone()
    conn.close()
    return jsonify({"total_users": total, "granted": granted, "denied": denied,
                    "fingerprints": fp_cnt, "learned": learned, "self_learn": SELF_LEARN})


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "scanner": "ZK9500 / ST-FE200 (web capture + agent)",
        "matcher": "ZKTeco libzkfp (ZKFPM_DBIdentify)",
        "zk_available": zk_sdk.available()[0],
        "match_threshold": MATCH_THRESHOLD,
        "feature_version": FEATURE_VERSION,
        "enroll_samples": ENROLL_SAMPLES,
        "self_learn": SELF_LEARN,
        "retry_pair_score": RETRY_PAIR_SCORE,
        "max_learned_templates": MAX_LEARNED_TEMPLATES,
        "max_admins": MAX_ADMINS,
        "encryption": "Fernet (AES-128)",
        "enroll_session_ttl_min": ENROLL_SESSION_TTL_MINUTES
    })


@app.route("/api/admin/backup", methods=["POST"])
def api_backup():
    err = require_admin()
    if err:
        return err
    path = create_backup()
    return jsonify({"status": "ok", "backup_path": Path(path).name, "message": f"Бэкап создан: {Path(path).name}"})


@app.route("/api/admin/backups")
def api_backups_list():
    err = require_admin()
    if err:
        return err
    files = sorted(BACKUP_DIR.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    return jsonify([{
        "name": p.name,
        "size_kb": round(p.stat().st_size / 1024),
        "created": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
        "kind": "reset" if p.name.startswith("reset_") else "backup",
    } for p in files[:20]])


@app.route("/api/admin/new-database", methods=["POST"])
def api_new_database():
    """Начать с чистой базы: снимок в backups/reset_*.db, затем очистка всех данных.
    Учётная запись администратора, который это сделал, сохраняется (логин и пароль)."""
    err = require_admin()
    if err:
        return err
    if not json_body().get("confirm"):
        return _deny("Нужно подтверждение", 400)
    actor = current_actor()
    who = actor_name()
    if AUTOSCAN.running:
        AUTOSCAN.stop(who)
    path = create_backup("reset_fingerprints")
    conn = get_db(); c = conn.cursor()
    for table in ("fingerprints", "access_log", "enroll_sessions", "audit_log"):
        c.execute(f"DELETE FROM {table}")
    if actor:
        c.execute("DELETE FROM users WHERE id != ?", (actor["id"],))
    else:
        c.execute("DELETE FROM users")
    c.execute("DELETE FROM sqlite_sequence WHERE name IN "
              "('fingerprints','access_log','audit_log')")
    _ensure_default_admin(conn)   # без admin в базе создаст admin / ChangeMe123
    audit("new_database", actor=who, details=f"старая база: {Path(path).name}", conn=conn)
    conn.commit()
    try:
        conn.execute("VACUUM")
    except Exception:
        pass
    conn.close()
    with _DENY_LOCK:
        _RECENT_DENIES.clear()
    with _CAP_LOCK:
        for rec in _CAPTURES.values():
            if rec.get("path"):
                Path(rec["path"]).unlink(missing_ok=True)
        _CAPTURES.clear()
    with _GALLERY_LOCK:
        global _GALLERY_DIRTY
        if _MATCHER is not None:
            _MATCHER.clear()
        _GALLERY.clear()
        _GALLERY_OWNER.clear()
        _GALLERY_TEMPLATES.clear()
        _GALLERY_DIRTY = False
    return jsonify({
        "status": "ok",
        "backup_path": Path(path).name,
        "message": f"Создана новая база. Старая сохранена: {Path(path).name}",
    })


@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    low = filename.replace("\\", "/").lower()
    folder, _, name = low.rpartition("/")
    if (folder not in STATIC_ALLOWED_DIRS or name.startswith(".")
            or Path(name).suffix not in STATIC_ALLOWED_EXT):
        return jsonify({"error": "forbidden"}), 403
    return send_from_directory(BASE_DIR, filename)


init_database()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    print(f"\n{'='*55}")
    print(f"  Пропускная система — http://0.0.0.0:{port}")
    print(f"  Первый вход: {DEFAULT_ADMIN_USER} / {DEFAULT_ADMIN_PASS}")
    print(f"  Ключ агента: файл .fp_api_key  (заголовок X-Api-Key)")
    print(f"{'='*55}\n")
    threading.Thread(target=warm_gallery, name="gallery-warmup", daemon=True).start()
    if AutoScanner.FLAG.exists():
        try:
            AUTOSCAN.start(AutoScanner.FLAG.read_text(encoding="utf-8").strip() or "system")
            print("  Автономный режим сканера: включён (восстановлен после перезапуска)\n")
        except Exception as e:
            print(f"  Автономный режим не запущен: {e}\n")
    try:
        from waitress import serve   # production-сервер: устойчивее встроенного dev-сервера Flask
        print(f"  Сервер: waitress, порт {port}")
        serve(app, host="0.0.0.0", port=port, threads=8)
    except ImportError:
        print("  [!] waitress не установлен (pip install -r requirements.txt) — запускаю dev-сервер Flask")
        app.run(debug=False, port=port, host="0.0.0.0", threaded=True)
