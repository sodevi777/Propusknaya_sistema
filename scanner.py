"""
Абстракция захвата отпечатка: Mock / File / libzkfp / Biokey (ST-FE200 / ZK9500).
"""
from __future__ import annotations
import argparse
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


class FingerprintCapture(ABC):
    @abstractmethod
    def capture(self) -> np.ndarray:
        ...

    def capture_with_template(self) -> tuple[np.ndarray, bytes | None]:
        """Снимок и шаблон ZK, если сканер его отдаёт (иначе шаблон извлечёт сервер)."""
        return self.capture(), None

    def capture_to_file(self, path: str) -> str:
        img = self.capture()
        cv2.imwrite(path, img)
        return path

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *args):
        self.close()


class FileCapture(FingerprintCapture):
    def __init__(self, image_path: str):
        self.path = image_path

    def capture(self) -> np.ndarray:
        img = cv2.imread(self.path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Не удалось прочитать: {self.path}")
        return img


# --- Демо-режим: реалистичные синтетические отпечатки ---------------------------
# Гребни «выращиваются» фильтрами Габора по полю направлений с ядром и дельтой —
# появляются настоящие окончания и развилки, поэтому алгоритм ZK работает с ними
# так же, как с живыми пальцами (свой палец ~200–800, чужой 0). Простые полоски
# ZK отвергает (оценка 0 даже сам с собой).
SYN_H, SYN_W = 375, 300
_GABOR = None
_MASTERS: dict[int, np.ndarray] = {}


def _gabor_kernels(n: int = 16, period: float = 8.5) -> list:
    ks = []
    for i in range(n):
        k = cv2.getGaborKernel((19, 19), 3.2, np.pi * i / n, period, 0.9, 0, ktype=cv2.CV_32F)
        ks.append(k - k.mean())
    return ks


def synthetic_master(seed: int) -> np.ndarray:
    """Узор пальца для seed (кэшируется): значения −1…1."""
    global _GABOR
    if seed in _MASTERS:
        return _MASTERS[seed]
    _GABOR = _GABOR or _gabor_kernels()
    r = np.random.RandomState(seed)
    ys, xs = np.mgrid[0:SYN_H, 0:SYN_W].astype(np.float32)
    cx, cy = r.uniform(0.35, 0.65) * SYN_W, r.uniform(0.3, 0.55) * SYN_H
    dx, dy = cx + r.uniform(-60, 60), cy + r.uniform(90, 150)
    th = 0.5 * (np.arctan2(ys - cy, xs - cx) - np.arctan2(ys - dy, xs - dx)) + r.uniform(0, np.pi)
    for _ in range(3):
        k = r.uniform(-1, 1, 2) * 0.02
        th += r.uniform(0.1, 0.35) * np.sin(k[0] * xs + k[1] * ys + r.uniform(0, 6.3))
    bins = (np.mod(th, np.pi) / np.pi * len(_GABOR)).astype(int) % len(_GABOR)
    img = r.normal(0, 1, (SYN_H, SYN_W)).astype(np.float32)
    for _ in range(12):
        out = np.zeros_like(img)
        for i, k in enumerate(_GABOR):
            m = bins == i
            if m.any():
                out[m] = cv2.filter2D(img, -1, k)[m]
        img = np.tanh(out / (out.std() + 1e-6) * 1.5)
    if len(_MASTERS) > 64:
        _MASTERS.clear()
    _MASTERS[seed] = img
    return img


def synthetic_capture(seed: int, rng: np.random.RandomState | None = None, dx: float = 0, dy: float = 0,
                      rot: float = 0.0, press: float = 1.0, noise: float = 12.0) -> np.ndarray:
    """Один «снимок» синтетического пальца: сдвиг, поворот (рад), нажим, шум."""
    rng = rng or np.random.RandomState()
    m = synthetic_master(seed)
    M = cv2.getRotationMatrix2D((SYN_W / 2, SYN_H / 2), float(np.degrees(rot)), 1.0)
    M[:, 2] += (dx, dy)
    img = cv2.warpAffine(m, M, (SYN_W, SYN_H), borderValue=0)
    ys, xs = np.mgrid[0:SYN_H, 0:SYN_W]
    e = ((xs - SYN_W / 2 - dx) / (SYN_W * 0.42 * press)) ** 2 + ((ys - SYN_H / 2 - dy) / (SYN_H * 0.46 * press)) ** 2
    img = img * np.clip(1.3 - e, 0, 1)
    out = 255 - (img * 0.5 + 0.5) * 200 * (e < 1.3)
    out = out + rng.normal(0, noise, out.shape)
    return cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0)


class MockCapture(FingerprintCapture):
    """Демо-сканер: каждый снимок — тот же синтетический палец (seed), но приложенный
    немного по-другому, как живой палец."""

    def __init__(self, seed: int = 42, size: tuple = (SYN_H, SYN_W)):
        self.seed = seed

    def capture(self) -> np.ndarray:
        rng = np.random.RandomState()
        return synthetic_capture(self.seed, rng, dx=rng.normal(0, 6), dy=rng.normal(0, 6),
                                 rot=rng.normal(0, 0.06), press=rng.uniform(0.92, 1.03),
                                 noise=rng.uniform(8, 14))


# Поиск DLL и PATH — общие с матчером (zk_sdk); старые имена оставлены для диагностики
from zk_sdk import add_dll_dir as _add_dll_dir, candidate_paths as _libzkfp_candidate_paths  # noqa: E402,F401
import zk_sdk  # noqa: E402


class LibZKFPCapture(FingerprintCapture):
    """Захват через libzkfp.dll (ZKFPM_*) — основной путь для ZK9500 на Windows.

    Библиотека общая с матчером (zk_sdk): здесь только открываем/закрываем сканер.
    ZKFPM_Terminate не вызываем — иначе пропал бы кэш шаблонов матчера.
    """

    def __init__(self, dll_path: str | None = None, timeout_sec: float = 15.0, sensor_index: int = 0):
        try:
            rt = zk_sdk.runtime(dll_path)
        except zk_sdk.ZKUnavailable as e:
            raise RuntimeError(str(e)) from e
        self._dll = rt.dll
        self._dll_path = rt.path
        self.timeout_sec = timeout_sec
        self.sensor_index = sensor_index
        self._handle = None
        self._w, self._h = 300, 375

    def open(self) -> None:
        import ctypes
        with zk_sdk._LOCK:
            n = self._dll.ZKFPM_GetDeviceCount()
            if n <= 0:
                raise RuntimeError("Сканер не найден (GetDeviceCount=0)")
            h = self._dll.ZKFPM_OpenDevice(self.sensor_index)
        if not h:
            raise RuntimeError("OpenDevice вернул 0 (сканер занят другой программой?)")
        self._handle = h
        try:
            buf = (ctypes.c_ubyte * 4)()
            size = ctypes.c_uint(4)
            if self._dll.ZKFPM_GetParameters(h, 1, buf, ctypes.byref(size)) == 0:
                self._w = int.from_bytes(bytes(buf[:4]), "little")
            size = ctypes.c_uint(4)
            if self._dll.ZKFPM_GetParameters(h, 2, buf, ctypes.byref(size)) == 0:
                self._h = int.from_bytes(bytes(buf[:4]), "little")
        except Exception:
            pass
        print(f"[libzkfp] Сканер открыт: {self._dll_path}, кадр {self._w}×{self._h}")

    def close(self) -> None:
        if self._handle:
            try:
                with zk_sdk._LOCK:
                    self._dll.ZKFPM_CloseDevice(self._handle)
            except Exception:
                pass
            self._handle = None

    def capture(self) -> np.ndarray:
        return self.capture_with_template()[0]

    def capture_with_template(self) -> tuple[np.ndarray, bytes | None]:
        """Снимок и шаблон ZK, который сканер считает сам (раньше выбрасывался)."""
        import ctypes
        import time
        if not self._handle:
            raise RuntimeError("Устройство не открыто")
        img_size = self._w * self._h
        img_buf = (ctypes.c_ubyte * img_size)()
        tpl_buf = (ctypes.c_ubyte * zk_sdk.TEMPLATE_MAX)()
        tpl_size = ctypes.c_uint(zk_sdk.TEMPLATE_MAX)
        deadline = time.time() + self.timeout_sec
        last = -1
        while time.time() < deadline:
            tpl_size.value = zk_sdk.TEMPLATE_MAX
            with zk_sdk._LOCK:
                rc = self._dll.ZKFPM_AcquireFingerprint(
                    self._handle, img_buf, img_size, tpl_buf, ctypes.byref(tpl_size)
                )
            last = rc
            if rc == 0:
                arr = np.frombuffer(img_buf, dtype=np.uint8).copy().reshape((self._h, self._w))
                tpl = bytes(tpl_buf[: tpl_size.value]) if tpl_size.value else None
                return arr, tpl
            time.sleep(0.15)
        raise RuntimeError(f"Таймаут ожидания пальца (последний код {last})")


class STFE200Capture(FingerprintCapture):
    """Захват через ActiveX Biokey.ocx / ZKFPEngX (обычно 32-bit Python + pywin32).

    Основной рабочий путь для ZK9500 — LibZKFPCapture (libzkfp.dll), не ActiveX.
    """

    PROG_IDS = (
        "ZKFPEngXControl.ZKFPEngX",
        "ZKFPEngX.ZKFPEngX",
        "ZKFinger.ZKFPEngX",
    )
    CLSID = "{CA69969C-2F27-41D3-954D-A48B941C3BA7}"
    TYPELIB_GUID = "{00000000-0000-0000-0000-000000000000}"  # заглушка; реальный GUID у OCX свой

    def __init__(self, timeout_sec: float = 15.0, sensor_index: int = 0):
        if sys.platform != "win32":
            raise RuntimeError("Biokey.ocx только на Windows")
        self.timeout_sec = timeout_sec
        self.sensor_index = sensor_index
        self._eng = None

    def open(self) -> None:
        try:
            import win32com.client
        except ImportError:
            raise RuntimeError("Нужен pywin32: pip install pywin32")
        last_err = None
        for name in list(self.PROG_IDS) + [self.CLSID]:
            try:
                self._eng = win32com.client.Dispatch(name)
                print(f"[Biokey] ActiveX: {name}")
                last_err = None
                break
            except Exception as e:
                last_err = e
        if self._eng is None:
            raise RuntimeError(
                f"Не удалось создать ActiveX ZKFPEngX: {last_err}. "
                "Для ZK9500 используйте --mode libzkfp (рекомендуется). "
                "Biokey.ocx обычно требует 32-bit Python + regsvr32."
            )
        for idx in (self.sensor_index, 0, 1):
            try:
                code = self._eng.InitEngine()
            except Exception:
                try:
                    code = self._eng.InitEngine(idx)
                except Exception as e:
                    print(f"[Biokey] InitEngine(SensorIndex={idx}) ошибка: {e}")
                    continue
            print(f"[Biokey] InitEngine(SensorIndex={idx}) = {code}")
            if code == 0:
                return
        raise RuntimeError(
            "InitEngine не открыл сканер. "
            "ZkFingerDemo работает → используйте --mode libzkfp с libzkfp.dll."
        )

    def close(self) -> None:
        if self._eng:
            try:
                self._eng.EndEngine()
            except Exception:
                pass
            self._eng = None

    def capture(self) -> np.ndarray:
        raise RuntimeError(
            "Biokey.ocx требует оконный контекст ActiveX. "
            "Используйте --mode libzkfp (рекомендуется) или демо-ПО."
        )


def get_capture(
    mode: str = "auto",
    timeout_sec: float = 15.0,
    sensor_index: int = 0,
    path: str | None = None,
    dll_path: str | None = None,
):
    mode = (mode or "auto").lower()
    if mode == "mock":
        return MockCapture()
    if mode == "file":
        if not path:
            raise ValueError("--path обязателен для mode=file")
        return FileCapture(path)
    if mode in ("libzkfp", "zk9500"):
        return LibZKFPCapture(dll_path=dll_path, timeout_sec=timeout_sec, sensor_index=sensor_index)
    if mode in ("st-fe200", "biokey"):
        return STFE200Capture(timeout_sec=timeout_sec, sensor_index=sensor_index)
    if mode == "auto":
        errors = []
        for m in ("libzkfp", "st-fe200"):
            try:
                return get_capture(
                    m, timeout_sec=timeout_sec, sensor_index=sensor_index,
                    path=path, dll_path=dll_path,
                )
            except Exception as e:
                errors.append(f"{m}: {e}")
        raise RuntimeError("auto: не удалось открыть сканер:\n" + "\n".join(errors))
    raise ValueError(f"Неизвестный mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description="Тест захвата отпечатка")
    parser.add_argument("--mode", default="libzkfp",
                        choices=["mock", "file", "st-fe200", "biokey", "libzkfp", "zk9500", "auto"])
    parser.add_argument("--path", default=None, help="Путь к BMP/JPG для mode=file")
    parser.add_argument("--dll", default=None, help="Полный путь к libzkfp.dll")
    parser.add_argument("--out", default="scan.bmp")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--sensor-index", type=int, default=0)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()

    if args.diagnose:
        bit = 64 if sys.maxsize > 2**32 else 32
        print(f"Python: {sys.version}")
        print(f"Разрядность: {bit}-bit")
        print(f"Платформа: {sys.platform}")
        print(f"cwd: {Path.cwd()}")
        print(f"scanner.py: {Path(__file__).resolve()}")
        print("\n=== libzkfp.dll (основной путь для ZK9500) ===")
        found_any = False
        for p in _libzkfp_candidate_paths(args.dll):
            ok = os.path.isfile(p)
            found_any = found_any or ok
            print(f"  [{'ЕСТЬ' if ok else 'нет '}] {p}")
        env = os.environ.get("LIBZKFP_DLL") or os.environ.get("FP_DLL")
        print(f"LIBZKFP_DLL / FP_DLL = {env or '(не задано)'}")
        if not found_any:
            print("→ DLL не видна. Скопируйте libzkfp.dll в sdk\\ или укажите --dll / LIBZKFP_DLL.")

        print("\n=== Biokey.ocx / COM (дополнительно, часто 32-bit) ===")
        try:
            import winreg
            found_com = False
            for root_name, root in (("HKCR", winreg.HKEY_CLASSES_ROOT),):
                for prog in STFE200Capture.PROG_IDS:
                    try:
                        winreg.OpenKey(root, prog)
                        print(f"  [ЕСТЬ] {root_name}\\{prog}")
                        found_com = True
                    except OSError:
                        print(f"  [нет ] {root_name}\\{prog}")
                try:
                    winreg.OpenKey(root, f"CLSID\\{STFE200Capture.CLSID}")
                    print(f"  [ЕСТЬ] CLSID {STFE200Capture.CLSID}")
                    found_com = True
                except OSError:
                    print(f"  [нет ] CLSID {STFE200Capture.CLSID}")
            if not found_com:
                print("  COM не зарегистрирован — для ZK9500 это нормально, используйте libzkfp.")
        except Exception as e:
            print(f"  Пропуск проверки реестра: {e}")

        print("\nРекомендация: python scanner.py --mode libzkfp --out test.bmp")
        return

    try:
        cap = get_capture(
            args.mode,
            timeout_sec=args.timeout,
            sensor_index=args.sensor_index,
            path=args.path,
            dll_path=args.dll,
        )
        with cap:
            path = cap.capture_to_file(args.out)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2] if img is not None else (0, 0)
        print(f"OK: {w}×{h}, сохранено → {path}")
    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
