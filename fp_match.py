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
MAX_LEARNED_TEMPLATES = 10    # лимит «выученных» шаблонов на пользователя
# Неудачная попытка, после которой тот же человек прошёл в течение окна,
# тоже запоминается — это как раз «трудный» вариант прикладывания пальца.
RETRY_WINDOW_SEC = 60
RETRY_MIN_SCORE = 0.70        # неудачный скан был близок к этому пользователю
# …и совпадает с успешным сканом. Было 0.78 — на реальной базе это пропускало 40% пар
# РАЗНЫХ людей (их пальцы в этом матчере похожи на 0.77–0.88), и в шаблоны человека
# могли попадать чужие пальцы. При 0.86 чужих пар проходит 0.4%.
RETRY_PAIR_SCORE = 0.86
RETRY_MAX_PER_PASS = 2        # не больше 2 таких шаблонов за проход (было: 11 разом, вытеснив все прежние)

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


class PreparedTemplate:
    """Разобранный шаблон: HOG-поле и точки. Готовится один раз и кэшируется."""
    __slots__ = ("ver", "hog", "pts", "pad", "n_pts")

    def __init__(self, vec: list):
        self.ver, hog, self.pts = _split_vector(vec)
        self.hog = np.ascontiguousarray(hog, dtype=np.float64)
        self.n_pts = len(self.pts)
        self.pad = np.full((TOP_KEYPOINTS, 2), np.nan, dtype=np.float32)
        self.pad[: self.n_pts] = self.pts[:TOP_KEYPOINTS]


def prepare_template(vec: list) -> PreparedTemplate:
    return PreparedTemplate(vec)


_BATCH = 512   # шаблонов за один шаг (ограничивает память при сравнении точек)


def _batch_orient(h1: np.ndarray, hogs: np.ndarray) -> np.ndarray:
    """То же, что _orient_score(h1, h2), сразу для всех шаблонов hogs (N, GH, GW, ORI) float64.

    NCC через суммы без копий срезов: b0·a0 = b·a0 (т.к. Σa0 = 0),
    ‖b0‖² = Σb² − (Σb)²/m.
    """
    n = hogs.shape[0]
    best = np.full(n, -1.0)
    h1 = h1.astype(np.float64)
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            y1a, y1b = max(0, dy), min(GH, GH + dy)
            x1a, x1b = max(0, dx), min(GW, GW + dx)
            y2a, y2b = max(0, -dy), min(GH, GH - dy)
            x2a, x2b = max(0, -dx), min(GW, GW - dx)
            a = h1[y1a:y1b, x1a:x1b]
            m = a.size
            if m < ORI * 4:
                continue
            a0 = a - a.mean()
            na = np.sqrt(np.einsum("ijk,ijk->", a0, a0))
            b = hogs[:, y2a:y2b, x2a:x2b]
            num = np.einsum("nijk,ijk->n", b, a0)
            sb = np.einsum("nijk->n", b)
            sbb = np.einsum("nijk,nijk->n", b, b)
            nb = np.sqrt(np.maximum(sbb - sb * sb / m, 0.0))
            ncc = np.zeros(n)
            good = (nb >= 1e-8) & (na >= 1e-8)
            ncc[good] = num[good] / (na * nb[good])
            best = np.maximum(best, ncc)
    return np.clip((best + 1.0) / 2.0, 0.0, 1.0)


def _batch_points(p1: np.ndarray, pad: np.ndarray, n2: np.ndarray, thr: float = 0.028) -> np.ndarray:
    """То же, что _point_score(p1, p2), сразу для всех шаблонов.

    pad: (N, K, 2) точки шаблонов, дополненные NaN; n2: (N,) сколько точек реально.
    """
    n = len(n2)
    out = np.zeros(n)
    n1 = len(p1)
    if n1 == 0 or n == 0:
        return out
    k = pad.shape[1]
    diff = p1.astype(np.float32)[None, :, None, :] - pad[:, None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1))          # (N, n1, k), float32 как в оригинале
    dist = np.where(np.isnan(dist), np.inf, dist)
    hit1 = (dist.min(axis=2) <= thr).sum(axis=1)        # точки пробы, нашедшие пару
    valid = np.arange(k)[None, :] < n2[:, None]
    hit2 = ((dist.min(axis=1) <= thr) & valid).sum(axis=1)
    has = n2 > 0
    small_probe = has & (n1 <= n2)
    out[small_probe] = hit1[small_probe] / n1
    big_probe = has & (n1 > n2)
    out[big_probe] = hit2[big_probe] / n2[big_probe]
    return out


def score_gallery(probe: list, prepared: list[PreparedTemplate]) -> dict[str, np.ndarray]:
    """Сравнение пробы со всеми шаблонами сразу. Результаты совпадают с match_pair()."""
    pv, h1, p1 = _split_vector(probe)
    n = len(prepared)
    block = np.zeros(n)
    points = np.zeros(n)
    compat = np.array([t.ver == FEATURE_VERSION for t in prepared], dtype=bool)
    if pv == FEATURE_VERSION and compat.any():
        idx = np.flatnonzero(compat)
        for s in range(0, len(idx), _BATCH):
            part = idx[s:s + _BATCH]
            hogs = np.stack([prepared[i].hog for i in part])
            pad = np.stack([prepared[i].pad for i in part])
            n2 = np.array([prepared[i].n_pts for i in part])
            block[part] = _batch_orient(h1, hogs)
            points[part] = _batch_points(p1, pad, n2)
    else:
        compat[:] = False
    score = 0.90 * block + 0.10 * points
    score[~compat] = 0.0
    block[~compat] = 0.0
    points[~compat] = 0.0
    ok = compat & (block >= MATCH_MIN_ORIENT) & (points >= MATCH_MIN_POINTS) & (score >= MATCH_THRESHOLD)
    return {"score": score, "block": block, "points": points, "ok": ok, "compat": compat}


def rank_users(probe: list, gallery: list[tuple]) -> list[tuple[float, int, dict]]:
    """Лучший шаблон каждого пользователя, по убыванию сходства.

    gallery: (user_id, vector[, template_id[, PreparedTemplate]]).
    """
    order: list[int] = []
    rows: dict[int, list[int]] = {}
    prepared: list[PreparedTemplate] = []
    tids: list = []
    for i, item in enumerate(gallery):
        uid = item[0]
        if uid not in rows:
            rows[uid] = []
            order.append(uid)
        rows[uid].append(i)
        tids.append(item[2] if len(item) > 2 else None)
        prepared.append(item[3] if len(item) > 3 and item[3] is not None else PreparedTemplate(item[1]))
    if not prepared:
        return []
    r = score_gallery(probe, prepared)
    ranked: list[tuple[float, int, dict]] = []
    for uid in order:
        idx = rows[uid]
        j = idx[int(np.argmax(r["score"][idx]))]      # первый максимум — как раньше
        ok = bool(r["ok"][j])
        if not r["compat"][j]:
            reason = "incompatible_template"
        else:
            reason = "ok" if ok else "below_threshold"
        d = {
            "score": float(r["score"][j]), "block": float(r["block"][j]),
            "points": float(r["points"][j]), "ok": ok, "reason": reason,
            "index": idx.index(j), "template_id": tids[j],
        }
        ranked.append((d["score"], uid, d))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def find_duplicate_owner(probe: list, gallery: list[tuple], exclude_user: int | None = None) -> dict | None:
    """Чей это палец, если система пропустила бы его как другого человека.

    Нужен при регистрации: один палец на двух людей — и оба перестают проходить
    (отрыв от второго кандидата ≈ 0).
    """
    others = [g for g in gallery if g[0] != exclude_user]
    for score, uid, d in rank_users(probe, others):
        if d["ok"]:
            return {"user_id": uid, "score": score}
        break
    return None


def decide_access(probe: list, gallery: list[tuple]) -> dict[str, Any]:
    """gallery: (user_id, vector[, template_id[, PreparedTemplate]])."""
    ranked = rank_users(probe, gallery)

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

    second_uid = next((uid for sc, uid, _ in ranked[1:] if uid != best_uid), None)
    reason = best_d.get("reason") or "below_threshold"
    if reason == "incompatible_template":
        err = "Шаблон в базе устарел — перерегистрируйте отпечаток"
    elif best_score < 0.40:
        err = "Неизвестный отпечаток: совпадений не найдено"
    elif best_d["ok"]:
        # Пороги пройдены, но второй человек слишком близко — раньше писалось
        # «нужно ≥ 0.82» при сходстве 0.91, что сбивало с толку
        reason = "ambiguous"
        err = (
            f"Отпечаток похож сразу на двух людей (сходство {best_score:.2f} и {second:.2f}, "
            f"отрыв {margin:.3f} < {MATCH_MARGIN}). Приложите палец ещё раз, ровнее"
        )
    else:
        failed = []
        if best_score < MATCH_THRESHOLD:
            failed.append(f"сходство {best_score:.2f} < {MATCH_THRESHOLD}")
        if best_d["block"] < MATCH_MIN_ORIENT:
            failed.append(f"узор {best_d['block']:.2f} < {MATCH_MIN_ORIENT}")
        if best_d["points"] < MATCH_MIN_POINTS:
            failed.append(f"точки {best_d['points']:.2f} < {MATCH_MIN_POINTS}")
        err = "Неизвестный отпечаток (" + "; ".join(failed) + ")"
    return {
        "access": False, "user_id": None, "score": best_score,
        "block": best_d["block"], "points": best_d["points"],
        "margin": margin, "reason": reason,
        "error": err,
        "template_id": None,
        "candidate_user_id": best_uid,
        "second_user_id": second_uid,
        "second_score": second,
    }


def closest_score(probe: list, templates: list) -> float:
    """Наибольшее сходство пробы с шаблонами (векторы или PreparedTemplate) — пакетно."""
    if not templates:
        return 0.0
    prepared = [t if isinstance(t, PreparedTemplate) else PreparedTemplate(t) for t in templates]
    return float(score_gallery(probe, prepared)["score"].max())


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
    closest = closest_score(probe, user_templates)
    if closest >= LEARN_DUP_SCORE:
        return {"learn": False, "reason": "duplicate", "closest": closest}
    return {"learn": True, "reason": "ok", "closest": closest}


def retry_learnable(failed_probe: list, failed_score: float, granted_probe: list,
                    failed_margin: float | None = None) -> bool:
    """Неудачная попытка перед успешной: стоит ли её запомнить.

    Запоминаем «трудное прикладывание» (низкое сходство), но НЕ «спорный» скан,
    похожий сразу на двух людей: такие сканы размывают границу между людьми,
    и после них путаются оба.
    """
    if failed_score < RETRY_MIN_SCORE:
        return False
    if failed_margin is not None and failed_margin < LEARN_MIN_MARGIN:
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


# alias: сходство пары шаблонов (используется при регистрации)
def cosine_similarity(v1, v2):
    return float(match_pair(v1, v2)["score"])
