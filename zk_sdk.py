# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""Официальный алгоритм ZKTeco из libzkfp.dll: шаблоны, сравнение, поиск по базе.

Один экземпляр библиотеки на процесс: `ZKFPM_Init` вызывается один раз и не
завершается (`ZKFPM_Terminate`) — иначе пропал бы кэш шаблонов матчера, которым
одновременно пользуются сканер, сайт и автономный режим.

Оценки ZK — от 0 до 1000: тот же палец даёт ~100–800 (сам с собой 1000),
другой палец — 0. Все вызовы DLL идут под одной блокировкой.
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import threading
import uuid
from contextlib import contextmanager
from ctypes import POINTER, byref, c_char_p, c_int, c_ubyte, c_uint, c_void_p
from pathlib import Path

import cv2
import numpy as np

TEMPLATE_MAX = 2048          # байт; реальные шаблоны ~300–1200
IMAGE_DPI = 500              # ZK9500 — 500 dpi

_LOCK = threading.RLock()
_RUNTIME = None


class ZKUnavailable(RuntimeError):
    """libzkfp.dll не найдена или не загрузилась."""


def candidate_paths(explicit: str | None = None) -> list[str]:
    """Все разумные места, где может лежать libzkfp.dll."""
    root = Path(__file__).resolve().parent
    cwd = Path.cwd()
    env = os.environ.get("LIBZKFP_DLL") or os.environ.get("FP_DLL") or ""
    names = ["libzkfp.dll", "libZKFP.dll", "ZKFP.dll"]
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    bases = [root / "sdk", root, cwd / "sdk", cwd,
             Path(r"C:\Windows\System32"), Path(r"C:\Windows\SysWOW64"),
             Path(pf) / "ZKTeco", Path(pf) / "ZKFinger", Path(pf86) / "ZKTeco", Path(pf86) / "ZKFinger"]
    out = [p for p in (explicit, env) if p] + [str(b / n) for b in bases for n in names]
    seen, uniq = set(), []
    for p in out:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


_DLL_DIRS: dict[str, object] = {}


def add_dll_dir(dll_dir: str) -> None:
    """Каталог DLL — в PATH и в список поиска DLL, но только один раз за процесс."""
    key = os.path.normcase(dll_dir)
    if key in _DLL_DIRS:
        return
    if key not in (os.path.normcase(x) for x in os.environ.get("PATH", "").split(os.pathsep)):
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
    handle = None
    if hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(dll_dir)   # держим ссылку, иначе каталог уберут
        except Exception:
            pass
    _DLL_DIRS[key] = handle


class _Runtime:
    def __init__(self, dll_path: str | None = None):
        if sys.platform != "win32":
            raise ZKUnavailable("libzkfp.dll работает только на Windows")
        tried, last = [], None
        self.dll = None
        for p in candidate_paths(dll_path):
            if not os.path.isfile(p):
                continue
            tried.append(p)
            add_dll_dir(str(Path(p).resolve().parent))
            try:
                self.dll = ctypes.WinDLL(p)
                self.path = p
                break
            except OSError as e:
                last = e
        if self.dll is None:
            bit = "64" if sys.maxsize > 2**32 else "32"
            raise ZKUnavailable(
                "Не найдена или не загрузилась libzkfp.dll (нужна для сканера и сравнения "
                f"отпечатков). Python {bit}-bit; положите DLL в папку sdk\\ или задайте LIBZKFP_DLL."
                + (f" Ошибка загрузки: {last}" if last else "")
                + (f" Пробовали: {', '.join(tried)}" if tried else "")
            )
        self._bind()
        rc = self.dll.ZKFPM_Init()
        if rc != 0:
            raise ZKUnavailable(f"ZKFPM_Init вернул {rc}")

    def _bind(self):
        d = self.dll
        d.ZKFPM_Init.restype = c_int
        d.ZKFPM_GetDeviceCount.restype = c_int
        d.ZKFPM_OpenDevice.argtypes = [c_int]
        d.ZKFPM_OpenDevice.restype = c_void_p
        d.ZKFPM_CloseDevice.argtypes = [c_void_p]
        d.ZKFPM_CloseDevice.restype = c_int
        d.ZKFPM_AcquireFingerprint.argtypes = [c_void_p, POINTER(c_ubyte), c_uint,
                                               POINTER(c_ubyte), POINTER(c_uint)]
        d.ZKFPM_AcquireFingerprint.restype = c_int
        try:
            d.ZKFPM_GetParameters.argtypes = [c_void_p, c_int, POINTER(c_ubyte), POINTER(c_uint)]
            d.ZKFPM_GetParameters.restype = c_int
        except AttributeError:
            pass
        d.ZKFPM_DBInit.restype = c_void_p
        d.ZKFPM_DBFree.argtypes = [c_void_p]
        d.ZKFPM_DBFree.restype = c_int
        d.ZKFPM_DBAdd.argtypes = [c_void_p, c_uint, POINTER(c_ubyte), c_uint]
        d.ZKFPM_DBAdd.restype = c_int
        d.ZKFPM_DBDel.argtypes = [c_void_p, c_uint]
        d.ZKFPM_DBDel.restype = c_int
        d.ZKFPM_DBClear.argtypes = [c_void_p]
        d.ZKFPM_DBClear.restype = c_int
        d.ZKFPM_DBMatch.argtypes = [c_void_p, POINTER(c_ubyte), c_uint, POINTER(c_ubyte), c_uint]
        d.ZKFPM_DBMatch.restype = c_int
        d.ZKFPM_DBIdentify.argtypes = [c_void_p, POINTER(c_ubyte), c_uint, POINTER(c_uint), POINTER(c_uint)]
        d.ZKFPM_DBIdentify.restype = c_int
        d.ZKFPM_DBMerge.argtypes = [c_void_p, POINTER(c_ubyte), POINTER(c_ubyte), POINTER(c_ubyte),
                                    POINTER(c_ubyte), POINTER(c_uint)]
        d.ZKFPM_DBMerge.restype = c_int
        d.ZKFPM_ExtractFromImage.argtypes = [c_void_p, c_char_p, c_uint, POINTER(c_ubyte), POINTER(c_uint)]
        d.ZKFPM_ExtractFromImage.restype = c_int


def runtime(dll_path: str | None = None) -> _Runtime:
    """Загруженная и инициализированная библиотека (одна на процесс)."""
    global _RUNTIME
    with _LOCK:
        if _RUNTIME is None:
            _RUNTIME = _Runtime(dll_path)
        return _RUNTIME


def available() -> tuple[bool, str]:
    try:
        runtime()
        return True, ""
    except ZKUnavailable as e:
        return False, str(e)


def _buf(data: bytes):
    return (c_ubyte * len(data)).from_buffer_copy(data)


class ZKMatcher:
    """Кэш шаблонов ZK (ZKFPM_DBInit): поиск 1:N и сравнение 1:1.

    ВАЖНО: в libzkfp кэш один на процесс — ZKFPM_DBInit всегда возвращает тот же
    дескриптор, DBFree очищает его целиком, повторный DBAdd того же fid даёт −13.
    Поэтому объект тоже один: получать только через matcher().
    fid — произвольное целое (в приложении — id строки таблицы fingerprints).
    """

    def __init__(self):
        rt = runtime()
        with _LOCK:
            self._h = rt.dll.ZKFPM_DBInit()
        if not self._h:
            raise ZKUnavailable("ZKFPM_DBInit не создал кэш шаблонов")
        self._dll = rt.dll
        self._fids: dict[int, bytes] = {}

    # --- кэш ---
    def add(self, fid: int, template: bytes) -> None:
        with _LOCK:
            if fid in self._fids:
                self._dll.ZKFPM_DBDel(self._h, fid)
            rc = self._dll.ZKFPM_DBAdd(self._h, fid, _buf(template), len(template))
            if rc != 0:
                raise ValueError(f"ZKFPM_DBAdd({fid}) вернул {rc}")
            self._fids[fid] = template

    def remove(self, fid: int) -> None:
        with _LOCK:
            if self._fids.pop(fid, None) is not None:
                self._dll.ZKFPM_DBDel(self._h, fid)

    def clear(self) -> None:
        with _LOCK:
            self._dll.ZKFPM_DBClear(self._h)
            self._fids.clear()

    def fids(self) -> set[int]:
        with _LOCK:
            return set(self._fids)

    def __len__(self) -> int:
        with _LOCK:
            return len(self._fids)

    @contextmanager
    def excluding(self, fids):
        """Временно убрать шаблоны из поиска (например, самого человека)."""
        with _LOCK:
            removed = {f: self._fids[f] for f in fids if f in self._fids}
            for f in removed:
                self.remove(f)
            try:
                yield self
            finally:
                for f, t in removed.items():
                    self.add(f, t)

    # --- сравнение ---
    def identify(self, template: bytes) -> tuple[int | None, int]:
        """Лучший шаблон в кэше: (fid, оценка 0–1000) или (None, 0)."""
        if not template:
            return None, 0
        fid, score = c_uint(0), c_uint(0)
        with _LOCK:
            if not self._fids:
                return None, 0
            rc = self._dll.ZKFPM_DBIdentify(self._h, _buf(template), len(template), byref(fid), byref(score))
        if rc != 0:
            return None, 0
        return int(fid.value), int(score.value)

    def match(self, a: bytes, b: bytes) -> int:
        """Сходство двух шаблонов 0–1000 (отрицательное — ошибка → 0)."""
        if not a or not b:
            return 0
        with _LOCK:
            rc = self._dll.ZKFPM_DBMatch(self._h, _buf(a), len(a), _buf(b), len(b))
        return max(0, int(rc))

    def merge(self, t1: bytes, t2: bytes, t3: bytes) -> bytes | None:
        """Склеить 3 скана одного пальца в регистрационный шаблон (как в демо ZK)."""
        out, n = (c_ubyte * TEMPLATE_MAX)(), c_uint(TEMPLATE_MAX)
        with _LOCK:
            rc = self._dll.ZKFPM_DBMerge(self._h, _buf(t1), _buf(t2), _buf(t3), out, byref(n))
        return bytes(out[: n.value]) if rc == 0 and n.value else None

    def extract_file(self, path: str) -> bytes | None:
        """Извлечь шаблон ZK напрямую из файла изображения на диске."""
        if not path:
            return None
        out, n = (c_ubyte * TEMPLATE_MAX)(), c_uint(TEMPLATE_MAX)
        with _LOCK:
            rc = self._dll.ZKFPM_ExtractFromImage(self._h, str(path).encode("mbcs"), IMAGE_DPI, out, byref(n))
        return bytes(out[: n.value]) if rc == 0 and n.value else None

    def extract(self, img: np.ndarray) -> bytes | None:
        """Шаблон ZK из изображения (для загруженных файлов и агента)."""
        path = Path(tempfile.gettempdir()) / f"zk_extract_{uuid.uuid4().hex}.bmp"
        cv2.imwrite(str(path), img)
        try:
            return self.extract_file(str(path))
        finally:
            path.unlink(missing_ok=True)


_SHARED: ZKMatcher | None = None


def matcher() -> ZKMatcher:
    """Единственный кэш ZK процесса: и поиск по базе, и служебные операции
    (извлечение шаблона, сравнение 1:1, склейка) — они кэш не меняют."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = ZKMatcher()
            _SHARED.clear()          # на случай, если кто-то уже добавлял шаблоны
        return _SHARED
