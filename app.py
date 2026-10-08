"""
Пропускная система — Flask-бэкенд
"""
from __future__ import annotations

from flask import Flask, jsonify, request, send_from_directory, session
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3, os, json, cv2, numpy as np, hashlib, uuid, tempfile, shutil, threading, secrets, time, base64
from datetime import datetime, timedelta
from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken

app = Flask(__name__)
CORS(app, supports_credentials=True)

BASE_DIR     = Path(__file__).parent
DB_PATH      = str(BASE_DIR / "fingerprints.db")
UPLOAD_DIR   = BASE_DIR / "uploads"
BACKUP_DIR   = BASE_DIR / "backups"
TEMP_DIR     = Path(tempfile.gettempdir()) / "fp_enroll"
KEY_PATH     = BASE_DIR / ".fp_secret.key"
FLASK_SECRET = BASE_DIR / ".fp_flask_secret"
API_KEY_PATH = BASE_DIR / ".fp_api_key"
UPLOAD_DIR.mkdir(exist_ok=True)
BACKUP_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

ALLOWED_EXT  = {"bmp", "jpg", "jpeg", "png", "tif", "tiff"}
# Пороги и кодер — в fp_match.py (v4, HOG, без усреднения шаблонов)
from fp_match import (
    ENROLL_PAIR_THRESHOLD,
    ENROLL_SAMPLES,
    FEATURE_VERSION,
    LEARN_DUP_SCORE,
    LEARN_MIN_MARGIN,
    LEARN_MIN_SCORE,
    MATCH_MARGIN,
    MATCH_MIN_ORIENT,
    MATCH_MIN_POINTS,
    MATCH_THRESHOLD,
    MAX_LEARNED_TEMPLATES,
    RETRY_WINDOW_SEC,
    cosine_similarity,
    decide_access,
    encode_fingerprint_image,
    find_duplicate_owner,
    learning_decision,
    prepare_template,
    match_pair,
    match_score,
    pick_template_to_evict,
    retry_learnable,
)

# Самообучение базы можно выключить: FP_SELF_LEARN=0
SELF_LEARN = os.environ.get("FP_SELF_LEARN", "1") != "0"

MAX_ADMINS = 2
ROLES = ["student", "teacher", "staff", "operator", "admin"]
PRIVILEGED_ROLES = {"admin", "operator"}
ENROLL_SESSION_TTL_MINUTES = 30
CAPTURE_TTL_SEC = 600
DEFAULT_ADMIN_USER = "admin"
DEFAULT_ADMIN_PASS = "ChangeMe123"
STATIC_DENIED_SUFFIX = {".db", ".key", ".pyc", ".py", ".zip"}
STATIC_DENIED_PREFIX = {"backups", "sdk", "__pycache__", "new", ".venv", "venv"}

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

if API_KEY_PATH.exists():
    AGENT_API_KEY = API_KEY_PATH.read_text(encoding="utf-8").strip()
else:
    AGENT_API_KEY = secrets.token_hex(24)
    API_KEY_PATH.write_text(AGENT_API_KEY, encoding="utf-8")
    try:
        os.chmod(API_KEY_PATH, 0o600)
    except Exception:
        pass

try:
    import fingerprint_feature_extractor as ffe
    FFE_AVAILABLE = True
except ImportError:
    FFE_AVAILABLE = False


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
    if not token or len(token) < 50:
        return False
    try:
        _FERNET.decrypt(token.encode("utf-8"))
        return True
    except Exception:
        return False


def count_admins(conn=None) -> int:
    own = conn is None
    if own:
        conn = get_db()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM users WHERE role='admin'")
    n = int(c.fetchone()[0])
    if own:
        conn.close()
    return n


def process_image_array(img: np.ndarray) -> dict:
    return encode_fingerprint_image(img)


def process_image_path(path: str) -> dict:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    return process_image_array(img)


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


def _purge_captures():
    now = time.time()
    dead = [k for k, v in _CAPTURES.items() if now - v["ts"] > CAPTURE_TTL_SEC]
    for k in dead:
        rec = _CAPTURES.pop(k, None)
        if rec:
            try:
                Path(rec["path"]).unlink(missing_ok=True)
            except Exception:
                pass


def store_capture(img: np.ndarray, seed: int | None, source: str) -> str:
    _purge_captures()
    cid = str(uuid.uuid4())
    path = str(TEMP_DIR / f"cap_{cid}.bmp")
    cv2.imwrite(path, img)
    with _CAP_LOCK:
        _CAPTURES[cid] = {"path": path, "ts": time.time(), "seed": seed, "source": source}
    return cid


def get_capture_record(cid: str) -> dict:
    _purge_captures()
    rec = _CAPTURES.get(cid)
    if not rec:
        raise ValueError("Скан не найден или истёк. Сделайте снимок заново.")
    return rec


def load_fp_from_payload():
    cid = None
    if request.files.get("image"):
        return process_image_array(load_image_from_request(request.files["image"]))
    if request.form.get("capture_id"):
        cid = request.form.get("capture_id")
    else:
        data = request.json or {}
        cid = data.get("capture_id")
        path = data.get("image_path", "")
        if path:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Файл не найден: {path}")
            return process_image_path(path)
    if cid:
        rec = get_capture_record(cid)
        return process_image_path(rec["path"])
    raise ValueError("Нужен скан со сканера (capture_id) или файл image")


def web_scan_image(reuse_capture_id: str | None = None):
    seed = None
    if reuse_capture_id and reuse_capture_id in _CAPTURES:
        seed = _CAPTURES[reuse_capture_id].get("seed")
    mode = os.environ.get("FP_MODE", "libzkfp")
    last_err = "сканер недоступен"
    try:
        from scanner import get_capture
        cap = get_capture(mode, timeout_sec=float(os.environ.get("FP_TIMEOUT", "12")),
                          sensor_index=int(os.environ.get("FP_SENSOR_INDEX", "0")))
        with cap:
            img = cap.capture()
        return img, None, "scanner"
    except Exception as e:
        last_err = str(e)
    try:
        from scanner import MockCapture
        if seed is None:
            seed = secrets.randbelow(10_000_000) + 1
        img = MockCapture(seed=seed, size=(300, 375)).capture()
        return img, seed, "mock"
    except Exception as e:
        raise RuntimeError(f"Сканер недоступен: {last_err}; mock: {e}")


# RLock: вложенный get_db() в том же потоке не вешает сервер (обычный Lock — дедлок).
_DB_LOCK = threading.RLock()
# Открытые соединения текущего потока — чтобы закрыть «забытые» при исключении.
_DB_OPEN = threading.local()


def _open_conns() -> list:
    if not hasattr(_DB_OPEN, "conns"):
        _DB_OPEN.conns = []
    return _DB_OPEN.conns


class _LockedConn:
    def __init__(self, conn):
        self._conn = conn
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
            _DB_LOCK.release()


def get_db():
    _DB_LOCK.acquire()
    try:
        conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA journal_mode=MEMORY")
        conn.execute("PRAGMA synchronous=OFF")
    except Exception:
        _DB_LOCK.release()
        raise
    locked = _LockedConn(conn)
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


# Кэш расшифрованных и разобранных шаблонов: id -> (hash, user_id, vector, PreparedTemplate).
# Расшифровка Fernet и разбор вектора — основная цена проверки, поэтому делаем их
# один раз; при каждом проходе база лишь сверяет список id/hash (новые — догружаем).
_GALLERY: dict[int, tuple] = {}
_GALLERY_LOCK = threading.Lock()


def load_gallery(c) -> list[tuple]:
    """Все шаблоны: [(user_id, vector, template_id, PreparedTemplate)] в порядке id."""
    c.execute("SELECT id, user_id, fingerprint_hash FROM fingerprints ORDER BY id")
    rows = c.fetchall()
    with _GALLERY_LOCK:
        live: dict[int, tuple] = {}
        missing: list[int] = []
        for r in rows:
            hit = _GALLERY.get(r["id"])
            if hit and hit[0] == r["fingerprint_hash"] and hit[1] == r["user_id"]:
                live[r["id"]] = hit
            else:
                missing.append(r["id"])
        for s in range(0, len(missing), 500):
            part = missing[s:s + 500]
            c.execute(
                f"SELECT id, user_id, fingerprint_hash, feature_vector FROM fingerprints "
                f"WHERE id IN ({','.join('?' * len(part))})", part,
            )
            for r in c.fetchall():
                try:
                    vec = json.loads(decrypt_data(r["feature_vector"]))
                except Exception:
                    continue
                live[r["id"]] = (r["fingerprint_hash"], int(r["user_id"]), vec, prepare_template(vec))
        _GALLERY.clear()
        _GALLERY.update(live)
        return [(v[1], v[2], tid, v[3]) for tid, v in sorted(live.items())]


def warm_gallery():
    """Расшифровать шаблоны заранее (при старте сервера), чтобы первый проход не ждал."""
    t = time.time()
    conn = get_db()
    try:
        n = len(load_gallery(conn.cursor()))
    finally:
        conn.close()
    print(f"[gallery] Шаблонов в памяти: {n} ({time.time() - t:.1f} с)")


def duplicate_error(c, vec: list, exclude_user: int | None = None):
    """Ответ 409, если этот палец уже зарегистрирован на другого человека, иначе None."""
    dup = find_duplicate_owner(vec, load_gallery(c), exclude_user=exclude_user)
    if not dup:
        return None
    c.execute("SELECT name FROM users WHERE id=?", (dup["user_id"],))
    row = c.fetchone()
    who = row["name"] if row else f"id={dup['user_id']}"
    return jsonify({
        "ok": False,
        "error": (f"Этот палец уже зарегистрирован: «{who}» (сходство {dup['score']:.2f}). "
                  f"Один палец нельзя записать на двух людей — иначе ни один из них не пройдёт."),
        "duplicate_user_id": dup["user_id"],
    }), 409


def _ensure_column(c, table, name, spec):
    c.execute(f"PRAGMA table_info({table})")
    if name not in [r[1] for r in c.fetchall()]:
        c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {spec}")


def init_database():
    conn = get_db()
    c = conn.cursor()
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
    _ensure_column(c, "enroll_sessions", "capture_seed", "INTEGER")
    _ensure_column(c, "enroll_sessions", "samples_json", "TEXT")  # список векторов (encrypted JSON)
    _ensure_column(c, "enroll_sessions", "target_user_id", "INTEGER")  # замена отпечатка у этого id
    # Самообучение: 'enroll' — шаблон регистрации, 'learned' — добавлен при проходе
    _ensure_column(c, "fingerprints", "source", "TEXT DEFAULT 'enroll'")
    _ensure_column(c, "fingerprints", "hits", "INTEGER DEFAULT 0")
    _ensure_column(c, "fingerprints", "last_matched", "TEXT")
    try:
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username)")
    except sqlite3.OperationalError:
        pass
    conn.commit()

    # Первый admin создаётся, только если в базе нет ни одного администратора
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
        conn.commit()
        print(f"[AUTH] Создан первый администратор: логин «{DEFAULT_ADMIN_USER}», "
              f"временный пароль «{DEFAULT_ADMIN_PASS}» — смените после входа.")
    conn.close()
    _migrate_encrypt_existing()
    cleanup_expired_sessions()


def _migrate_encrypt_existing():
    conn = get_db()
    c = conn.cursor()
    updated = 0
    c.execute("SELECT id, feature_vector FROM fingerprints WHERE feature_vector IS NOT NULL")
    for row in c.fetchall():
        fv = row["feature_vector"]
        if fv and not is_encrypted(fv):
            c.execute("UPDATE fingerprints SET feature_vector=? WHERE id=?",
                      (encrypt_data(fv), row["id"]))
            updated += 1
    c.execute("SELECT session_id, feature_vector FROM enroll_sessions")
    for row in c.fetchall():
        fv = row["feature_vector"]
        if fv and not is_encrypted(fv):
            c.execute("UPDATE enroll_sessions SET feature_vector=? WHERE session_id=?",
                      (encrypt_data(fv), row["session_id"]))
            updated += 1
    if updated:
        conn.commit()
    conn.close()


def audit(action: str, actor: str = "system", target_id: int = None, details: str = ""):
    conn = get_db()
    c = conn.cursor()
    c.execute(
        "INSERT INTO audit_log (action, actor, target_id, details, timestamp) VALUES (?,?,?,?,?)",
        (action, actor, target_id, details, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def cleanup_expired_sessions() -> int:
    cutoff = (datetime.now() - timedelta(minutes=ENROLL_SESSION_TTL_MINUTES)).isoformat()
    conn = get_db()
    c = conn.cursor()
    c.execute("DELETE FROM enroll_sessions WHERE created_at < ?", (cutoff,))
    deleted = c.rowcount
    conn.commit()
    conn.close()
    if deleted:
        audit("cleanup_sessions", details=f"Удалено просроченных сессий: {deleted}")
    return deleted


def create_backup(prefix: str = "fingerprints") -> str:
    """Согласованная копия БД в backups/. Ротация (10 шт.) — только для обычных бэкапов;
    снимки перед сбросом базы (prefix='reset_fingerprints') не удаляются."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = BACKUP_DIR / f"{prefix}_{ts}.db"
    n = 1
    while dest.exists():
        n += 1
        dest = BACKUP_DIR / f"{prefix}_{ts}_{n}.db"
    conn = get_db()
    try:
        out = sqlite3.connect(str(dest))
        conn._conn.backup(out)   # SQLite backup API: корректная копия даже при открытой БД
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
    uid = session.get("user_id")
    if not uid:
        return None
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id, name, role, username, must_change_password FROM users WHERE id=?", (uid,))
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None


def actor_name() -> str:
    u = current_actor()
    if u:
        return u.get("username") or u.get("name") or "web"
    if _agent_key_ok():
        return "agent"
    return request.headers.get("X-Actor", "web")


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
    if _agent_key_ok():
        return None
    u = current_actor()
    if not u:
        return _deny("Нужна авторизация", 401)
    if u["role"] != "admin":
        return _deny("Только администратор")
    if u.get("must_change_password"):
        return _deny("Смените временный пароль перед работой", 403)
    return None


def can_assign_role(role: str) -> bool:
    if role not in ROLES:
        return False
    u = current_actor()
    if _agent_key_ok():
        # агент: всё равно нельзя превысить лимит админов
        if role == "admin" and count_admins() >= MAX_ADMINS:
            return False
        return True
    if not u:
        return False
    if role in PRIVILEGED_ROLES and u["role"] != "admin":
        return False
    if role == "admin" and count_admins() >= MAX_ADMINS:
        return False
    return u["role"] in PRIVILEGED_ROLES


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    d = request.json or {}
    username = (d.get("username") or "").strip()
    password = d.get("password") or ""
    if not username or not password:
        return _deny("Укажите логин и пароль", 400)
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    if not row or not row["password_hash"] or not check_password_hash(row["password_hash"], password):
        audit("login_fail", actor=username)
        return _deny("Неверный логин или пароль", 401)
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
    d = request.json or {}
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
    conn.commit(); conn.close()
    audit("password_change", actor=actor_name(), target_id=u["id"])
    return jsonify({"status": "ok"})


@app.route("/api/scanner/capture", methods=["POST"])
def api_scanner_capture():
    data = request.json or {}
    purpose = data.get("purpose", "auth")
    if purpose != "auth":
        err = require_privileged()
        if err:
            return err
    if AUTOSCAN.running:
        return jsonify({"error": "Сканер работает в автономном режиме. "
                                 "Остановите его, чтобы сканировать вручную."}), 409
    reuse = data.get("reuse_capture_id")
    try:
        img, seed, source = web_scan_image(reuse)
    except Exception as e:
        return jsonify({"error": str(e)}), 503
    cid = store_capture(img, seed, source)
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
        "message": "Скан получен" + (" (демо-режим без USB-сканера)" if source == "mock" else ""),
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
    search    = request.args.get("search", "").strip()
    date_from = request.args.get("from", "")
    date_to   = request.args.get("to", "")
    conn = get_db(); c = conn.cursor()
    q = """SELECT al.id, u.name AS fio, u.department,
                  al.status AS activation_type,
                  al.timestamp AS activation_time,
                  al.details, u.id AS user_id
           FROM access_log al LEFT JOIN users u ON al.user_id = u.id WHERE 1=1"""
    p = []
    if search:    q += " AND u.name LIKE ?";     p.append(f"%{search}%")
    if date_from: q += " AND al.timestamp >= ?"; p.append(date_from)
    if date_to:   q += " AND al.timestamp <= ?"; p.append(_inclusive_end(date_to))
    q += " ORDER BY al.timestamp DESC LIMIT 200"
    c.execute(q, p)
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/audit")
def get_audit():
    err = require_privileged()
    if err:
        return err
    limit = min(int(request.args.get("limit", 100)), 500)
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT * FROM audit_log ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/users")
def get_users():
    err = require_privileged()
    if err:
        return err
    conn = get_db(); c = conn.cursor()
    c.execute("""
        SELECT u.id, u.name, u.role, u.department, u.email, u.phone, u.address, u.created_at,
               u.username,
               (SELECT COUNT(*) FROM fingerprints f WHERE f.user_id = u.id) AS fp_count,
               (SELECT COUNT(*) FROM fingerprints f
                 WHERE f.user_id = u.id AND f.source = 'learned') AS learned_count
        FROM users u ORDER BY u.name""")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return jsonify(rows)


@app.route("/api/users/<int:uid>", methods=["GET"])
def get_user(uid):
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id, name, role, department, email, phone, address, created_at, username FROM users WHERE id=?", (uid,))
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    user = dict(row)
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
    d = request.json or {}
    role = d.get("role")
    if role and role not in ROLES:
        return jsonify({"error": f"Роль должна быть одной из: {', '.join(ROLES)}"}), 400
    if role and not can_assign_role(role):
        return _deny("Назначать администратора/оператора может только администратор")
    actor = current_actor()   # до get_db(): current_actor сам открывает базу
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT role FROM users WHERE id=?", (uid,))
    existing = c.fetchone()
    if not existing:
        conn.close()
        return jsonify({"error": "Не найден"}), 404
    if actor and actor["role"] != "admin" and existing["role"] in PRIVILEGED_ROLES:
        conn.close()
        return _deny("Оператор не может менять учётные записи администраторов")
    c.execute(
        "UPDATE users SET name=?,role=?,department=?,email=?,phone=?,address=? WHERE id=?",
        (d.get("name"), d.get("role"), d.get("department"),
         d.get("email"), d.get("phone"), d.get("address"), uid)
    )
    conn.commit(); conn.close()
    audit("user_update", actor=actor_name(), target_id=uid, details=d.get("name", ""))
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
    c.execute("DELETE FROM fingerprints WHERE user_id=?", (uid,))
    c.execute("DELETE FROM users WHERE id=?", (uid,))
    conn.commit(); conn.close()
    audit("user_delete", actor=actor_name(), target_id=uid, details=name)
    return jsonify({"status": "deleted"})


@app.route("/api/roles")
def get_roles():
    u = current_actor()
    roles = [
        {"value": "student",  "label": "Студент"},
        {"value": "teacher",  "label": "Преподаватель"},
        {"value": "staff",    "label": "Сотрудник"},
        {"value": "operator", "label": "Оператор"},
        {"value": "admin",    "label": "Администратор"},
    ]
    n_adm = count_admins()
    if not u or u["role"] != "admin":
        roles = [r for r in roles if r["value"] not in PRIVILEGED_ROLES]
    elif n_adm >= MAX_ADMINS:
        roles = [r for r in roles if r["value"] != "admin"]
    return jsonify(roles)


@app.route("/api/fingerprint/enroll/start", methods=["POST"])
def enroll_start():
    err = require_privileged()
    if err:
        return err
    cleanup_expired_sessions()
    try:
        fp = load_fp_from_payload()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    conn = get_db(); c = conn.cursor()
    # Грубый дубликат по hash (точный матч — на authenticate с новым кодером)
    c.execute("SELECT user_id FROM fingerprints WHERE fingerprint_hash=?", (fp["hash"],))
    if c.fetchone():
        conn.close()
        return jsonify({"error": "Этот отпечаток уже зарегистрирован в системе"}), 409
    # Похожий палец уже есть у другого человека — регистрировать нельзя
    dup = duplicate_error(c, fp["feature_vector"])
    if dup:
        conn.close()
        return dup

    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    samples = [fp["feature_vector"]]
    enc_vec = encrypt_data(json.dumps(fp["feature_vector"]))
    enc_samples = encrypt_data(json.dumps(samples))
    c.execute(
        """INSERT INTO enroll_sessions
           (session_id, feature_vector, fingerprint_hash, created_at, verified, samples_json)
           VALUES (?,?,?,?,0,?)""",
        (session_id, enc_vec, fp["hash"], now, enc_samples)
    )
    conn.commit(); conn.close()
    audit("enroll_start", actor=actor_name(),
          details=f"session={session_id[:8]}… minutiae={fp['minutiae_count']}")
    remaining = ENROLL_SAMPLES - 1
    return jsonify({
        "status": "awaiting_samples",
        "session_id": session_id,
        "samples_done": 1,
        "samples_needed": ENROLL_SAMPLES,
        "minutiae_count": fp["minutiae_count"],
        "message": f"Скан 1/{ENROLL_SAMPLES} принят. Приложите тот же палец ещё {remaining} раз(а)."
    })


@app.route("/api/fingerprint/enroll/verify", methods=["POST"])
def enroll_verify():
    """Добавляет очередной скан в сессию. Нужно ENROLL_SAMPLES согласованных сканов."""
    err = require_privileged()
    if err:
        return err
    session_id = request.form.get("session_id") or (request.json or {}).get("session_id")
    if not session_id:
        return jsonify({"error": "Нужен session_id"}), 400
    try:
        fp2 = load_fp_from_payload()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    conn = get_db(); c = conn.cursor()
    c.execute(
        "SELECT feature_vector, samples_json, verified FROM enroll_sessions WHERE session_id=?",
        (session_id,),
    )
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Сессия регистрации не найдена или истекла."}), 404

    samples = []
    if row["samples_json"]:
        try:
            samples = json.loads(decrypt_data(row["samples_json"]))
        except Exception:
            samples = []
    if not samples:
        samples = [json.loads(decrypt_data(row["feature_vector"]))]

    # Каждый скан сверяем с базой: первый мог пройти проверку, а следующий — нет
    dup = duplicate_error(c, fp2["feature_vector"])
    if dup:
        conn.close()
        return dup

    # Новый скан должен быть похож на КАЖДЫЙ уже принятый
    pair_sims = [cosine_similarity(s, fp2["feature_vector"]) for s in samples]
    min_sim = min(pair_sims) if pair_sims else 0.0
    if min_sim < ENROLL_PAIR_THRESHOLD:
        conn.close()
        return jsonify({
            "ok": False,
            "error": (
                f"Скан не совпал с предыдущими (мин. сходство {min_sim:.2f} "
                f"< {ENROLL_PAIR_THRESHOLD}). Приложите тот же палец."
            ),
            "similarity": round(min_sim, 3),
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
        }), 400

    samples.append(fp2["feature_vector"])
    done = len(samples) >= ENROLL_SAMPLES
    enc_samples = encrypt_data(json.dumps(samples))
    # feature_vector оставляем первым сканом (НЕ среднее) — auth идёт по всем samples
    c.execute(
        "UPDATE enroll_sessions SET samples_json=?, verified=? WHERE session_id=?",
        (enc_samples, 1 if done else 0, session_id),
    )
    conn.commit(); conn.close()

    if not done:
        return jsonify({
            "ok": True,
            "complete": False,
            "similarity": round(min_sim, 3),
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан {len(samples)}/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })
    return jsonify({
        "ok": True,
        "complete": True,
        "similarity": round(min_sim, 3),
        "samples_done": len(samples),
        "samples_needed": ENROLL_SAMPLES,
        "message": f"Все {ENROLL_SAMPLES} скана согласованы. Можно подтвердить регистрацию.",
    })


@app.route("/api/fingerprint/enroll/confirm", methods=["POST"])
def enroll_confirm():
    err = require_privileged()
    if err:
        return err
    session_id = None
    user_data = {}
    fp2 = None
    try:
        if request.files.get("image") or request.form.get("capture_id") or request.form.get("session_id"):
            session_id = request.form.get("session_id")
            user_data = {
                "name":       (request.form.get("name") or "").strip(),
                "role":       request.form.get("role", "student"),
                "department": request.form.get("department", ""),
                "email":      request.form.get("email", ""),
                "phone":      request.form.get("phone", ""),
                "address":    request.form.get("address", ""),
                "username":   (request.form.get("username") or "").strip(),
                "password":   request.form.get("password") or "",
            }
            if request.files.get("image") or request.form.get("capture_id"):
                fp2 = load_fp_from_payload()
        else:
            data = request.json or {}
            session_id = data.get("session_id")
            user_data = {
                "name":       (data.get("name") or "").strip(),
                "role":       data.get("role", "student"),
                "department": data.get("department", ""),
                "email":      data.get("email", ""),
                "phone":      data.get("phone", ""),
                "address":    data.get("address", ""),
                "username":   (data.get("username") or "").strip(),
                "password":   data.get("password") or "",
            }
            if data.get("capture_id") or data.get("image_path"):
                fp2 = load_fp_from_payload()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    if not session_id:
        return jsonify({"error": "Нужен session_id"}), 400
    if not user_data["name"]:
        return jsonify({"error": "ФИО обязательно"}), 400
    if user_data["role"] not in ROLES:
        user_data["role"] = "student"
    if not can_assign_role(user_data["role"]):
        if user_data["role"] == "admin":
            return _deny(f"В системе уже {MAX_ADMINS} администратора — больше создать нельзя")
        return _deny("Назначать оператора/администратора может только администратор")

    conn = get_db(); c = conn.cursor()
    c.execute(
        "SELECT feature_vector, fingerprint_hash, verified, samples_json FROM enroll_sessions WHERE session_id=?",
        (session_id,),
    )
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Сессия регистрации не найдена или истекла."}), 404

    samples = []
    if row["samples_json"]:
        try:
            samples = json.loads(decrypt_data(row["samples_json"]))
        except Exception:
            samples = []
    if not samples:
        samples = [json.loads(decrypt_data(row["feature_vector"]))]
    hash1 = row["fingerprint_hash"]
    sim = 1.0
    if fp2 is not None:
        # Скан, присланный вместе с подтверждением, — такой же полноправный скан:
        # проверяем на дубль и согласованность и добавляем к шаблонам (раньше терялся)
        dup = duplicate_error(c, fp2["feature_vector"])
        if dup:
            conn.close()
            return dup
        sim = min(cosine_similarity(s, fp2["feature_vector"]) for s in samples)
        if sim < ENROLL_PAIR_THRESHOLD:
            conn.close()
            return jsonify({
                "error": f"Отпечатки не совпадают (сходство {sim:.2f} < {ENROLL_PAIR_THRESHOLD}).",
                "similarity": round(sim, 3)
            }), 400
        samples.append(fp2["feature_vector"])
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
        return jsonify({"error": f"Лимит администраторов: {MAX_ADMINS}"}), 403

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
    c.execute(
        """INSERT INTO users (name,role,department,email,phone,address,created_at,username,password_hash,must_change_password)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (user_data["name"], user_data["role"], user_data["department"],
         user_data["email"], user_data["phone"], user_data["address"], now,
         user_data["username"], pwd_hash, must_change)
    )
    uid = c.lastrowid
    # Каждый скан — отдельный шаблон. Auth берёт лучший. БЕЗ усреднения.
    for i, vec in enumerate(samples):
        digest = hashlib.sha256((json.dumps(vec) + str(i)).encode("utf-8")).hexdigest()
        c.execute(
            "INSERT INTO fingerprints (user_id,fingerprint_hash,feature_vector,minutiae_count,registered_at) VALUES (?,?,?,?,?)",
            (uid, digest, encrypt_data(json.dumps(vec)), 0, now)
        )
    c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
    conn.commit(); conn.close()

    audit("enroll_confirm", actor=actor_name(),
          target_id=uid, details=f"{user_data['name']} ({user_data['role']}) templates={len(samples)}")
    result = {
        "status": "registered",
        "ok": True,
        "user_id": uid,
        "name": user_data["name"],
        "role": user_data["role"],
        "templates": len(samples),
        "similarity": round(sim, 3),
        "message": f"Регистрация успешна. Сохранено шаблонов: {len(samples)}.",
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
    data = request.json or {}
    session_id = data.get("session_id")
    if session_id:
        conn = get_db(); c = conn.cursor()
        c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
        conn.commit(); conn.close()
        audit("enroll_cancel", actor=actor_name(), details=f"session={session_id[:8]}…")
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
        session_id = request.form.get("session_id") or (request.get_json(silent=True) or {}).get("session_id")
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    conn = get_db(); c = conn.cursor()
    c.execute("SELECT id, name FROM users WHERE id=?", (uid,))
    user = c.fetchone()
    if not user:
        conn.close()
        return jsonify({"error": "Пользователь не найден"}), 404
    dup = duplicate_error(c, fp["feature_vector"], exclude_user=uid)
    if dup:
        conn.close()
        return dup

    now = datetime.now().isoformat()
    if not session_id:
        session_id = str(uuid.uuid4())
        c.execute(
            """INSERT INTO enroll_sessions
               (session_id, feature_vector, fingerprint_hash, created_at, verified, samples_json, target_user_id)
               VALUES (?,?,?,?,0,?,?)""",
            (session_id, encrypt_data(json.dumps(fp["feature_vector"])), fp["hash"], now,
             encrypt_data(json.dumps([fp["feature_vector"]])), uid),
        )
        conn.commit(); conn.close()
        return jsonify({
            "status": "awaiting_samples",
            "session_id": session_id,
            "samples_done": 1,
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан 1/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })

    c.execute("SELECT samples_json FROM enroll_sessions WHERE session_id=? AND target_user_id=?",
              (session_id, uid))
    row = c.fetchone()
    if not row:
        conn.close()
        return jsonify({"error": "Сессия замены не найдена или истекла. Начните заново."}), 404
    samples = json.loads(decrypt_data(row["samples_json"]))
    min_sim = min(cosine_similarity(v, fp["feature_vector"]) for v in samples)
    if min_sim < ENROLL_PAIR_THRESHOLD:
        conn.close()
        return jsonify({
            "error": (f"Скан не совпал с предыдущими (мин. сходство {min_sim:.2f} "
                      f"< {ENROLL_PAIR_THRESHOLD}). Приложите тот же палец."),
            "similarity": round(min_sim, 3),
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
            "similarity": round(min_sim, 3),
            "samples_done": len(samples),
            "samples_needed": ENROLL_SAMPLES,
            "message": f"Скан {len(samples)}/{ENROLL_SAMPLES} принят. Снимите палец и приложите снова.",
        })

    # Все сканы согласованы — заменяем шаблоны (выученные тоже: они от старого пальца)
    c.execute("DELETE FROM fingerprints WHERE user_id=?", (uid,))
    for i, vec in enumerate(samples):
        digest = hashlib.sha256((json.dumps(vec) + str(i) + uuid.uuid4().hex).encode("utf-8")).hexdigest()
        c.execute(
            "INSERT INTO fingerprints (user_id,fingerprint_hash,feature_vector,minutiae_count,registered_at,source) "
            "VALUES (?,?,?,?,?,'enroll')",
            (uid, digest, encrypt_data(json.dumps(vec)), 0, now),
        )
    c.execute("DELETE FROM enroll_sessions WHERE session_id=?", (session_id,))
    conn.commit(); conn.close()
    audit("fp_replace", actor=actor_name(), target_id=uid,
          details=f"{user['name']}: шаблонов {len(samples)}, мин. сходство {min_sim:.2f}")
    return jsonify({
        "status": "fingerprint_added",
        "user_id": uid,
        "templates": len(samples),
        "similarity": round(min_sim, 3),
        "message": f"Отпечаток заменён: сохранено шаблонов {len(samples)}.",
    })


@app.route("/api/users/<int:uid>/learned", methods=["DELETE"])
def reset_learned(uid):
    """Сбросить выученные шаблоны пользователя (шаблоны регистрации остаются)."""
    err = require_privileged()
    if err:
        return err
    conn = get_db(); c = conn.cursor()
    c.execute("DELETE FROM fingerprints WHERE user_id=? AND source='learned'", (uid,))
    deleted = c.rowcount
    conn.commit(); conn.close()
    audit("fp_learn_reset", actor=actor_name(), target_id=uid, details=f"удалено={deleted}")
    return jsonify({"status": "ok", "deleted": deleted})


# Недавние неудачные попытки: если следом тот же человек проходит, неудачный
# скан тоже запоминается — так база учится на «трудных» прикладываниях.
_RECENT_DENIES: list[dict] = []
_DENY_LOCK = threading.Lock()


def _remember_deny(vec: list, decision: dict):
    if not decision.get("candidate_user_id"):
        return
    now = time.time()
    with _DENY_LOCK:
        _RECENT_DENIES[:] = [d for d in _RECENT_DENIES if now - d["ts"] <= RETRY_WINDOW_SEC]
        _RECENT_DENIES.append({
            "ts": now, "vec": vec,
            "uid": decision["candidate_user_id"], "score": decision["score"],
        })
        del _RECENT_DENIES[:-20]


def _pop_retry_candidates(uid: int) -> list[dict]:
    now = time.time()
    with _DENY_LOCK:
        fresh = [d for d in _RECENT_DENIES if now - d["ts"] <= RETRY_WINDOW_SEC]
        mine = [d for d in fresh if d["uid"] == uid]
        _RECENT_DENIES[:] = [d for d in fresh if d["uid"] != uid]
    return mine


def _store_learned(c, uid: int, vec: list, now: str) -> int:
    """Добавляет выученный шаблон; при переполнении вытесняет самый бесполезный."""
    digest = hashlib.sha256((json.dumps(vec) + uuid.uuid4().hex).encode("utf-8")).hexdigest()
    c.execute(
        """INSERT INTO fingerprints
           (user_id,fingerprint_hash,feature_vector,minutiae_count,registered_at,source,hits)
           VALUES (?,?,?,?,?,'learned',0)""",
        (uid, digest, encrypt_data(json.dumps(vec)), 0, now),
    )
    new_id = c.lastrowid
    # Новый шаблон не вытесняем сразу (у него ещё 0 срабатываний) — иначе база
    # перестанет подстраиваться под изменения пальца после заполнения лимита.
    c.execute(
        "SELECT id, hits, last_matched, registered_at FROM fingerprints "
        "WHERE user_id=? AND source='learned' AND id != ?", (uid, new_id),
    )
    learned = [dict(r) for r in c.fetchall()]
    evicted = 0
    while len(learned) + 1 > MAX_LEARNED_TEMPLATES:
        victim = pick_template_to_evict(learned)
        c.execute("DELETE FROM fingerprints WHERE id=?", (victim,))
        learned = [t for t in learned if t["id"] != victim]
        evicted += 1
    return evicted


def _self_learn(c, probe: list, decision: dict, user_templates: list[list], now: str) -> dict:
    """Дообучение базы после успешного прохода. Возвращает сводку для журнала."""
    uid = decision["user_id"]
    info = {"added": 0, "evicted": 0}
    known = list(user_templates)

    if learning_decision(probe, known, decision)["learn"]:
        info["evicted"] += _store_learned(c, uid, probe, now)
        info["added"] += 1
        known.append(probe)

    # Неудачные попытки этого же человека за последнюю минуту
    for d in _pop_retry_candidates(uid):
        if not retry_learnable(d["vec"], d["score"], probe):
            continue
        closest = max((match_pair(d["vec"], t)["score"] for t in known), default=0.0)
        if closest >= LEARN_DUP_SCORE:
            continue
        info["evicted"] += _store_learned(c, uid, d["vec"], now)
        info["added"] += 1
        known.append(d["vec"])
    return info


@app.route("/api/fingerprint/authenticate", methods=["POST"])
def api_authenticate():
    try:
        fp = load_fp_from_payload()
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
    """Проверка доступа + журнал + самообучение. Общая для API и автономного сканера."""
    conn = get_db(); c = conn.cursor()
    gallery = load_gallery(c)
    decision = decide_access(fp["feature_vector"], gallery)
    now = datetime.now().isoformat()
    learn_info = None
    if decision["access"]:
        uid = decision["user_id"]
        # Какой шаблон «пропустил» человека — нужно для вытеснения бесполезных
        if decision.get("template_id"):
            c.execute("UPDATE fingerprints SET hits=COALESCE(hits,0)+1, last_matched=? WHERE id=?",
                      (now, decision["template_id"]))
        if SELF_LEARN:
            user_tpls = [g[1] for g in gallery if g[0] == uid]
            learn_info = _self_learn(c, fp["feature_vector"], decision, user_tpls, now)
        c.execute("SELECT name, role, department FROM users WHERE id=?", (uid,))
        u = c.fetchone()
        status = "ACCESS_GRANTED"
        result = {
            "access": True,
            "user_id": uid,
            "name": u["name"] if u else "?",
            "role": u["role"] if u else "",
            "department": u["department"] if u else "",
            "similarity": round(decision["score"], 3),
            "block": round(decision["block"], 3),
            "points": round(decision["points"], 3),
            "margin": round(decision["margin"], 3),
        }
        details = result["name"]
        if learn_info:
            result["learned"] = learn_info["added"]
            if learn_info["added"]:
                details += f" (база дообучена: +{learn_info['added']})"
    else:
        uid = None
        status = "ACCESS_DENIED"
        result = {
            "access": False,
            "error": decision["error"] or "Неизвестный отпечаток",
            "similarity": round(decision["score"], 3),
            "block": round(decision["block"], 3),
            "points": round(decision["points"], 3),
            "margin": round(decision["margin"], 3),
            "threshold": MATCH_THRESHOLD,
        }
        details = result["error"]
        if SELF_LEARN:
            _remember_deny(fp["feature_vector"], decision)

    c.execute(
        "INSERT INTO access_log (user_id,status,timestamp,details) VALUES (?,?,?,?)",
        (uid, status, now, details),
    )
    conn.commit(); conn.close()
    if learn_info and learn_info["added"]:
        audit("fp_learn", target_id=uid,
              details=f"+{learn_info['added']} шаблон(ов), вытеснено {learn_info['evicted']}")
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
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reset_state()

    def _reset_state(self):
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
        return {
            "running": self.running,
            "started_at": self.started_at,
            "started_by": self.started_by,
            "device": self.device,
            "error": self.error,
            "granted": self.granted,
            "denied": self.denied,
            "events": self.events[:15],
        }

    def _event(self, ok: bool, text: str, similarity=None):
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
            cap = None
            try:
                cap = get_capture(mode, timeout_sec=self.WAIT_SEC, sensor_index=sensor)
                cap.open()
                self.device = "ожидает палец"
                self.error = None
                while not self._stop.is_set():
                    try:
                        img = cap.capture()
                    except RuntimeError as e:
                        if "Таймаут" in str(e):
                            continue          # палец не приложили — ждём дальше
                        raise
                    self._handle(img)
                    self._stop.wait(self.AFTER_SCAN_SEC)
            except Exception as e:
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
        self.device = "остановлен"

    def _handle(self, img):
        try:
            self._check(img)
        except Exception as e:
            # Ошибка проверки не должна ни останавливать сканер, ни держать блокировку БД
            self.denied += 1
            self._event(False, f"Ошибка проверки: {e}")
            print(f"[autoscan] ошибка проверки: {e}")
        finally:
            release_thread_db()

    def _check(self, img):
        try:
            fp = process_image_array(img)
        except ValueError as e:
            self.denied += 1
            self._event(False, str(e))
            return
        r = authenticate_features(fp)
        if r["access"]:
            self.granted += 1
            text = f"{r['name']} ({ROLE_LABEL_RU.get(r['role'], r['role'])})"
            if r.get("learned"):
                text += f" · база дообучена +{r['learned']}"
            self._event(True, text, r["similarity"])
        else:
            self.denied += 1
            self._event(False, r["error"], r["similarity"])


ROLE_LABEL_RU = {"student": "Студент", "teacher": "Преподаватель", "staff": "Сотрудник",
                 "operator": "Оператор", "admin": "Администратор"}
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
    conn = get_db(); c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM users");          total   = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM access_log WHERE status='ACCESS_GRANTED'"); granted = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM access_log WHERE status='ACCESS_DENIED'");  denied  = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM fingerprints");   fp_cnt  = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM fingerprints WHERE source='learned'"); learned = c.fetchone()[0]
    conn.close()
    return jsonify({"total_users": total, "granted": granted, "denied": denied,
                    "fingerprints": fp_cnt, "learned": learned, "self_learn": SELF_LEARN})


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "scanner": "ZK9500 / ST-FE200 (web capture + agent)",
        "match_threshold": MATCH_THRESHOLD,
        "match_margin": MATCH_MARGIN,
        "match_min_orient": MATCH_MIN_ORIENT,
        "match_min_points": MATCH_MIN_POINTS,
        "feature_version": FEATURE_VERSION,
        "enroll_samples": ENROLL_SAMPLES,
        "self_learn": SELF_LEARN,
        "learn_min_score": LEARN_MIN_SCORE,
        "learn_min_margin": LEARN_MIN_MARGIN,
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
    if not (request.json or {}).get("confirm"):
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
    conn.commit(); conn.close()
    with _DENY_LOCK:
        _RECENT_DENIES.clear()
    with _GALLERY_LOCK:
        _GALLERY.clear()
    init_database()   # без admin в базе создаст admin / ChangeMe123
    audit("new_database", actor=who, details=f"старая база: {Path(path).name}")
    return jsonify({
        "status": "ok",
        "backup_path": Path(path).name,
        "message": f"Создана новая база. Старая сохранена: {Path(path).name}",
    })


@app.route("/api/admin/cleanup", methods=["POST"])
def api_cleanup():
    err = require_privileged()
    if err:
        return err
    deleted = cleanup_expired_sessions()
    return jsonify({"status": "ok", "deleted_sessions": deleted})


@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>")
def serve_static(filename):
    low = filename.replace("\\", "/").lower()
    if any(low.endswith(s) for s in STATIC_DENIED_SUFFIX):
        return jsonify({"error": "forbidden"}), 403
    first = low.split("/")[0]
    if first in STATIC_DENIED_PREFIX or low.startswith("."):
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
    app.run(debug=False, port=port, host="0.0.0.0")
