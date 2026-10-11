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


class MockCapture(FingerprintCapture):
    def __init__(self, seed: int = 42, size: tuple = (300, 400)):
        self.seed = seed
        self.size = size

    def capture(self) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        h, w = self.size
        img = np.zeros((h, w), dtype=np.uint8)
        for i in range(8, h - 8, 12):
            cv2.line(img, (20, i), (w - 20, i + rng.randint(-4, 5)), 200, 2)
        noise = rng.randint(0, 40, (h, w), dtype=np.uint8)
        img = cv2.add(img, noise)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        return img


def _libzkfp_candidate_paths(explicit: str | None = None) -> list[str]:
    """Все разумные места, где может лежать libzkfp.dll."""
    root = Path(__file__).resolve().parent
    cwd = Path.cwd()
    env = os.environ.get("LIBZKFP_DLL") or os.environ.get("FP_DLL") or ""
    names = ["libzkfp.dll", "libZKFP.dll", "ZKFP.dll"]
    bases = [
        root / "sdk",
        root,
        cwd / "sdk",
        cwd,
        Path(r"C:\Windows\System32"),
        Path(r"C:\Windows\SysWOW64"),
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ZKTeco",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ZKFinger",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "ZKTeco",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "ZKFinger",
    ]
    out: list[str] = []
    if explicit:
        out.append(explicit)
    if env:
        out.append(env)
    for base in bases:
        for name in names:
            out.append(str(base / name))
    # уникальные, с сохранением порядка
    seen = set()
    uniq = []
    for p in out:
        key = os.path.normcase(os.path.abspath(p))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


_DLL_DIRS: dict[str, object] = {}


def _add_dll_dir(dll_dir: str) -> None:
    """Каталог DLL — в PATH и в список поиска DLL, но только один раз за процесс."""
    key = os.path.normcase(dll_dir)
    if key in _DLL_DIRS:
        return
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if key not in (os.path.normcase(x) for x in parts):
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
    handle = None
    if hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(dll_dir)   # держим ссылку, иначе каталог уберут
        except Exception:
            pass
    _DLL_DIRS[key] = handle


class LibZKFPCapture(FingerprintCapture):
    """Захват через libzkfp.dll (ZKFPM_*) — основной путь для ZK9500 на Windows."""

    def __init__(self, dll_path: str | None = None, timeout_sec: float = 15.0, sensor_index: int = 0):
        if sys.platform != "win32":
            raise RuntimeError("libzkfp доступен только на Windows")
        import ctypes
        self.timeout_sec = timeout_sec
        self.sensor_index = sensor_index
        self._dll = None
        self._handle = None
        self._w = 0
        self._h = 0

        candidates = _libzkfp_candidate_paths(dll_path)
        tried: list[str] = []
        last: Exception | None = None
        for p in candidates:
            exists = os.path.isfile(p)
            tried.append(f"{'✓' if exists else '·'} {p}")
            if not exists:
                continue
            # Зависимые DLL часто лежат рядом — добавим каталог в PATH (один раз:
            # раньше PATH удлинялся при каждом скане)
            dll_dir = str(Path(p).resolve().parent)
            _add_dll_dir(dll_dir)
            try:
                self._dll = ctypes.WinDLL(p)
                self._dll_path = p
                break
            except Exception as e:
                last = e
                print(f"[libzkfp] Не удалось загрузить {p}: {e}")

        if self._dll is None:
            bit = "64" if sys.maxsize > 2**32 else "32"
            lines = [
                "Не найден / не загружен libzkfp.dll.",
                f"Python: {bit}-bit. DLL должна быть той же разрядности.",
                "Проверенные пути:",
                *tried[:20],
                "",
                "Что сделать:",
                "  1) Скопируйте libzkfp.dll (и соседние dll из SDK) в папку проекта:\\sdk\\",
                "  2) Или укажите явно:",
                '     set LIBZKFP_DLL=C:\\полный\\путь\\к\\libzkfp.dll',
                "     python scanner.py --mode libzkfp --out test.bmp",
                "  3) Диагностика: python scanner.py --diagnose",
            ]
            if last is not None:
                lines.insert(1, f"Последняя ошибка загрузки: {last}")
            raise RuntimeError("\n".join(lines))
        self._bind(self._dll)

    def _bind(self, dll):
        import ctypes
        dll.ZKFPM_Init.restype = ctypes.c_int
        dll.ZKFPM_Terminate.restype = ctypes.c_int
        dll.ZKFPM_GetDeviceCount.restype = ctypes.c_int
        dll.ZKFPM_OpenDevice.argtypes = [ctypes.c_int]
        dll.ZKFPM_OpenDevice.restype = ctypes.c_void_p
        dll.ZKFPM_CloseDevice.argtypes = [ctypes.c_void_p]
        dll.ZKFPM_CloseDevice.restype = ctypes.c_int
        dll.ZKFPM_GetCaptureParamsEx = getattr(dll, "ZKFPM_GetCaptureParamsEx", None)
        dll.ZKFPM_AcquireFingerprint.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.POINTER(ctypes.c_uint),
        ]
        dll.ZKFPM_AcquireFingerprint.restype = ctypes.c_int
        # Optional parameters API
        try:
            dll.ZKFPM_GetParameters.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_uint)
            ]
            dll.ZKFPM_GetParameters.restype = ctypes.c_int
        except Exception:
            pass

    def open(self) -> None:
        import ctypes
        print(f"[libzkfp] DLL: {self._dll_path}")
        print(f"[libzkfp] Python: {64 if sys.maxsize > 2**32 else 32}-bit")
        rc = self._dll.ZKFPM_Init()
        print(f"[libzkfp] ZKFPM_Init = {rc}")
        if rc != 0:
            raise RuntimeError(f"ZKFPM_Init={rc}")
        n = self._dll.ZKFPM_GetDeviceCount()
        print(f"[libzkfp] GetDeviceCount = {n}")
        if n <= 0:
            self._dll.ZKFPM_Terminate()
            raise RuntimeError("Сканер не найден (GetDeviceCount=0)")
        h = self._dll.ZKFPM_OpenDevice(self.sensor_index)
        print(f"[libzkfp] OpenDevice({self.sensor_index}) handle={h}")
        if not h:
            self._dll.ZKFPM_Terminate()
            raise RuntimeError("OpenDevice вернул 0")
        self._handle = h
        # Try read width/height
        self._w, self._h = 300, 375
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
        print(f"[libzkfp] Готов. Кадр {self._w}×{self._h}")

    def close(self) -> None:
        if self._handle and self._dll:
            try:
                self._dll.ZKFPM_CloseDevice(self._handle)
            except Exception:
                pass
            self._handle = None
            try:
                self._dll.ZKFPM_Terminate()
            except Exception:
                pass

    def capture(self) -> np.ndarray:
        import ctypes
        import time
        if not self._handle:
            raise RuntimeError("Устройство не открыто")
        img_size = self._w * self._h
        img_buf = (ctypes.c_ubyte * img_size)()
        tpl_buf = (ctypes.c_ubyte * 2048)()
        tpl_size = ctypes.c_uint(2048)
        print(f"[libzkfp] Приложите палец (до {self.timeout_sec} с)…")
        deadline = time.time() + self.timeout_sec
        last = -1
        while time.time() < deadline:
            tpl_size.value = 2048
            rc = self._dll.ZKFPM_AcquireFingerprint(
                self._handle, img_buf, img_size, tpl_buf, ctypes.byref(tpl_size)
            )
            last = rc
            if rc == 0:
                arr = np.frombuffer(img_buf, dtype=np.uint8).copy()
                arr = arr.reshape((self._h, self._w))
                print(f"[libzkfp] Кадр {self._w}×{self._h}, template={tpl_size.value} байт")
                return arr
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
