"""Сопоставление отпечатков (v4).

Храним НЕСКОЛЬКО шаблонов одного пальца (сканы при регистрации), при проверке
берём лучший score. Шаблоны не усредняем — усреднение ломало auth тем же пальцем.

Признаки: поле ориентаций гребней (HOG-блоки) + сильные углы.
Сдвиг учитывается перебором смещения сетки.
"""
from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np

FEATURE_VERSION = 4
GH, GW, ORI = 10, 8, 8
TOP_KEYPOINTS = 40
MIN_KEYPOINTS = 8
MAX_SHIFT = 2

MATCH_THRESHOLD = 0.82
MATCH_MIN_ORIENT = 0.86
MATCH_MIN_POINTS = 0.05
MATCH_MARGIN = 0.04

ENROLL_PAIR_THRESHOLD = 0.78
ENROLL_SAMPLES = 3

# --- Самообучение базы (адаптивные шаблоны) ---
# При успешном проходе скан добавляется к шаблонам пользователя, если совпадение
# уверенное и скан несёт новую информацию (не копия уже сохранённого).
LEARN_MIN_SCORE = 0.83        # не ниже порога допуска + небольшой запас
LEARN_MIN_MARGIN = 0.06       # отрыв от второго кандидата строже, чем для допуска
LEARN_DUP_SCORE = 0.97        # почти копия существующего шаблона — не сохраняем
MAX_LEARNED_TEMPLATES = 20    # лимит «выученных» шаблонов на пользователя
# Неудачная попытка, после которой тот же человек прошёл в течение окна,
# тоже запоминается — это как раз «трудный» вариант прикладывания пальца.
RETRY_WINDOW_SEC = 60
RETRY_MIN_SCORE = 0.70        # неудачный скан был близок к этому пользователю
RETRY_PAIR_SCORE = ENROLL_PAIR_THRESHOLD  # и совпадает с успешным сканом

_HOG_LEN = GH * GW * ORI
_HEADER = 4
_PTS_LEN = TOP_KEYPOINTS * 2


def preprocess_fingerprint(img: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Пустое изображение")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.equalizeHist(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def _hog(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    h, w = gray.shape
    ori = np.mod(ang, np.pi)
    cell_h = h / GH
    cell_w = w / GW
    ys, xs = np.indices((h, w))
    cy = np.clip((ys / cell_h).astype(np.int32), 0, GH - 1)
    cx = np.clip((xs / cell_w).astype(np.int32), 0, GW - 1)
    bins = np.clip((ori / np.pi * ORI).astype(np.int32), 0, ORI - 1)
    flat = (cy * GW + cx) * ORI + bins
    acc = np.bincount(flat.ravel(), weights=mag.ravel(), minlength=GH * GW * ORI)
    hist = acc.reshape(GH, GW, ORI).astype(np.float32)
    nrm = np.linalg.norm(hist, axis=2, keepdims=True) + 1e-6
    return hist / nrm


def _extract_keypoints(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    proc = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    corners = cv2.goodFeaturesToTrack(
        proc, maxCorners=TOP_KEYPOINTS, qualityLevel=0.02, minDistance=8
    )
    if corners is None or len(corners) < MIN_KEYPOINTS:
        harris = cv2.cornerHarris(np.float32(proc), 2, 3, 0.04)
        ys, xs = np.where(harris > 0.05 * (harris.max() + 1e-8))
        if len(xs) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        strengths = harris[ys, xs]
        order = np.argsort(strengths)[::-1][:TOP_KEYPOINTS]
        return np.stack([xs[order] / w, ys[order] / h], axis=1).astype(np.float32)
    pts = corners.reshape(-1, 2)
    pts[:, 0] /= float(w)
    pts[:, 1] /= float(h)
    return pts.astype(np.float32)


def encode_fingerprint_image(img: np.ndarray) -> dict[str, Any]:
    gray = preprocess_fingerprint(img)
    hog = _hog(gray)
    kpts = _extract_keypoints(gray)
    if len(kpts) < MIN_KEYPOINTS:
        raise ValueError(
            f"Плохое качество скана: особых точек {len(kpts)} "
            f"(нужно ≥ {MIN_KEYPOINTS}). Приложите палец плотнее."
        )
    pts_flat = np.full(TOP_KEYPOINTS * 2, -1.0, dtype=np.float32)
    n = min(len(kpts), TOP_KEYPOINTS)
    pts_flat[: n * 2] = kpts[:n].reshape(-1)
    header = np.array(
        [float(FEATURE_VERSION), float(n), float(hog.mean()), float(hog.std())],
        dtype=np.float32,
    )
    arr = np.concatenate([header, hog.reshape(-1), pts_flat])
    return {
        "hash": hashlib.sha256(arr.tobytes()).hexdigest(),
        "feature_vector": arr.tolist(),
        "minutiae_count": int(n),
        "feature_version": FEATURE_VERSION,
    }


def _split_vector(vec: list[float]) -> tuple[int, np.ndarray, np.ndarray]:
    a = np.array(vec, dtype=np.float32)
    if len(a) < _HEADER + _HOG_LEN:
        return 0, np.zeros((GH, GW, ORI), np.float32), np.zeros((0, 2), np.float32)
    ver = int(round(float(a[0])))
    if ver != FEATURE_VERSION:
        return ver, np.zeros((GH, GW, ORI), np.float32), np.zeros((0, 2), np.float32)
    n_pts = int(max(0, min(TOP_KEYPOINTS, round(float(a[1])))))
    hog = a[_HEADER:_HEADER + _HOG_LEN].reshape(GH, GW, ORI)
    pts_flat = a[_HEADER + _HOG_LEN:_HEADER + _HOG_LEN + _PTS_LEN]
    if n_pts > 0 and len(pts_flat) >= n_pts * 2:
        pts = pts_flat[: n_pts * 2].reshape(n_pts, 2)
        pts = pts[pts[:, 0] >= 0]
    else:
        pts = np.zeros((0, 2), dtype=np.float32)
    return ver, hog, pts


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _orient_score(h1: np.ndarray, h2: np.ndarray) -> float:
    best = -1.0
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            y1a, y1b = max(0, dy), min(GH, GH + dy)
            x1a, x1b = max(0, dx), min(GW, GW + dx)
            y2a, y2b = max(0, -dy), min(GH, GH - dy)
            x2a, x2b = max(0, -dx), min(GW, GW - dx)
            a = h1[y1a:y1b, x1a:x1b]
            b = h2[y2a:y2b, x2a:x2b]
            if a.size < ORI * 4 or a.shape != b.shape:
                continue
            best = max(best, _ncc(a, b))
    return float(max(0.0, min(1.0, (best + 1.0) / 2.0)))


def _point_score(pts1: np.ndarray, pts2: np.ndarray, thr: float = 0.028) -> float:
    if pts1 is None or pts2 is None or len(pts1) == 0 or len(pts2) == 0:
        return 0.0

    def cover(src, dst) -> float:
        hit = 0
        for p in src:
            if float(np.linalg.norm(dst - p, axis=1).min()) <= thr:
                hit += 1
        return hit / len(src)

    if len(pts1) <= len(pts2):
        return float(cover(pts1, pts2))
    return float(cover(pts2, pts1))


def match_pair(vec1: list, vec2: list) -> dict[str, Any]:
    v1, h1, p1 = _split_vector(vec1)
    v2, h2, p2 = _split_vector(vec2)
    if v1 != FEATURE_VERSION or v2 != FEATURE_VERSION:
        return {
            "score": 0.0, "block": 0.0, "points": 0.0,
            "ok": False, "reason": "incompatible_template",
        }
    block = _orient_score(h1, h2)
    points = _point_score(p1, p2)
    score = 0.90 * block + 0.10 * points
    ok = (
        block >= MATCH_MIN_ORIENT
        and points >= MATCH_MIN_POINTS
        and score >= MATCH_THRESHOLD
    )
    return {
        "score": float(score),
        "block": float(block),
        "points": float(points),
        "ok": bool(ok),
        "reason": "ok" if ok else "below_threshold",
    }


def match_against_gallery(probe: list, templates: list[list]) -> dict[str, Any]:
    if not templates:
        return {
            "score": 0.0, "block": 0.0, "points": 0.0,
            "ok": False, "reason": "empty_gallery", "index": -1,
        }
    best = None
    best_i = -1
    for i, tpl in enumerate(templates):
        d = match_pair(probe, tpl)
        if best is None or d["score"] > best["score"]:
            best, best_i = d, i
    assert best is not None
    best["index"] = best_i
    return best


def decide_access(probe: list, gallery: list[tuple]) -> dict[str, Any]:
    """gallery: (user_id, vector) или (user_id, vector, template_id)."""
    by_user: dict[int, list[list]] = {}
    tids: dict[int, list] = {}
    for item in gallery:
        uid, vec = item[0], item[1]
        by_user.setdefault(uid, []).append(vec)
        tids.setdefault(uid, []).append(item[2] if len(item) > 2 else None)

    ranked: list[tuple[float, int, dict]] = []
    for uid, tpls in by_user.items():
        d = match_against_gallery(probe, tpls)
        d["template_id"] = tids[uid][d["index"]]
        ranked.append((d["score"], uid, d))
    ranked.sort(key=lambda x: x[0], reverse=True)

    if not ranked:
        return {
            "access": False, "user_id": None, "score": 0.0,
            "block": 0.0, "points": 0.0, "margin": 0.0,
            "reason": "empty_gallery",
            "error": "В базе нет зарегистрированных отпечатков",
        }

    best_score, best_uid, best_d = ranked[0]
    second = 0.0
    for sc, uid, _ in ranked[1:]:
        if uid != best_uid:
            second = sc
            break
    margin = best_score - second
    granted = bool(best_d["ok"])
    if second > 0:
        granted = granted and margin >= MATCH_MARGIN

    if granted:
        return {
            "access": True, "user_id": best_uid, "score": best_score,
            "block": best_d["block"], "points": best_d["points"],
            "margin": margin, "reason": "ok", "error": None,
            "template_id": best_d["template_id"],
            "candidate_user_id": best_uid,
        }

    if best_d.get("reason") == "incompatible_template":
        err = "Шаблон в базе устарел — перерегистрируйте отпечаток"
    elif best_score < 0.40:
        err = "Неизвестный отпечаток: совпадений не найдено"
    else:
        err = (
            f"Неизвестный отпечаток (сходство {best_score:.2f}, "
            f"нужно ≥ {MATCH_THRESHOLD}; блок={best_d['block']:.2f}, "
            f"точки={best_d['points']:.2f})"
        )
    return {
        "access": False, "user_id": None, "score": best_score,
        "block": best_d["block"], "points": best_d["points"],
        "margin": margin, "reason": best_d.get("reason") or "below_threshold",
        "error": err,
        "template_id": None,
        "candidate_user_id": best_uid,
    }


def learning_decision(probe: list, user_templates: list[list], decision: dict) -> dict[str, Any]:
    """Стоит ли добавить успешный скан к шаблонам пользователя.

    Добавляем, только если допуск уверенный (score/margin с запасом) и скан
    не является почти копией уже сохранённого шаблона — иначе база
    забьётся одинаковыми сканами и ничему не научится.
    """
    if not decision.get("access"):
        return {"learn": False, "reason": "denied"}
    if decision["score"] < LEARN_MIN_SCORE:
        return {"learn": False, "reason": "low_score"}
    if decision["margin"] < LEARN_MIN_MARGIN:
        return {"learn": False, "reason": "low_margin"}
    closest = max((match_pair(probe, t)["score"] for t in user_templates), default=0.0)
    if closest >= LEARN_DUP_SCORE:
        return {"learn": False, "reason": "duplicate", "closest": closest}
    return {"learn": True, "reason": "ok", "closest": closest}


def retry_learnable(failed_probe: list, failed_score: float, granted_probe: list) -> bool:
    """Неудачная попытка перед успешной: тот же ли это палец."""
    if failed_score < RETRY_MIN_SCORE:
        return False
    return match_pair(failed_probe, granted_probe)["score"] >= RETRY_PAIR_SCORE


def pick_template_to_evict(learned: list[dict]) -> Any:
    """Какой выученный шаблон удалить при переполнении.

    learned: [{"id", "hits", "last_matched", "registered_at"}]. Удаляем тот,
    что реже всего помогал пройти; при равенстве — давно не срабатывавший.
    Шаблоны регистрации сюда не передаются и не удаляются никогда.
    """
    if not learned:
        return None
    victim = min(
        learned,
        key=lambda t: (t.get("hits") or 0, t.get("last_matched") or t.get("registered_at") or ""),
    )
    return victim["id"]


# aliases for app.py compatibility
def match_score(vec1, vec2):
    return match_pair(vec1, vec2)


def cosine_similarity(v1, v2):
    return float(match_pair(v1, v2)["score"])
