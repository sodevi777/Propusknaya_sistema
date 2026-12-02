# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""Сопоставление отпечатков (v5) — официальный алгоритм ZKTeco из libzkfp.dll.

Шаблон — минуции пальца (окончания и развилки гребней), который считает сам сканер
(или ZKFPM_ExtractFromImage для загруженного снимка). Оценки ZK от 0 до 1000:
тот же палец ~100–800 (сам с собой 1000), другой палец — 0.

Почему не прежний матчер (v4, поле направлений гребней): на реальной базе пальцы
разных людей были похожи на 0.83–0.85 при своём 0.87–0.89 — похожие пальцы путались,
честные проходы отсекались правилом отрыва. Шаблоны v4 с v5 несовместимы —
нужна перерегистрация.

Храним НЕСКОЛЬКО шаблонов одного пальца (склейка 3 сканов регистрации, сами сканы
и выученные при проходах), при проверке ищем лучший по всей базе (DBIdentify).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Any

import numpy as np

import zk_sdk

FEATURE_VERSION = 5

# Порог совпадения по шкале ZK (0–1000). Другой палец на реальных и синтетических
# снимках даёт 0, свой — от ~100 (половина пальца закрыта) до ~800. 60 — с запасом
# ниже минимальных честных оценок и выше нуля чужих.
MATCH_THRESHOLD = int(os.environ.get("FP_ZK_THRESHOLD", "60"))

ENROLL_SAMPLES = 3
ENROLL_PAIR_THRESHOLD = MATCH_THRESHOLD   # сканы регистрации — один и тот же палец
MIN_SELF_SCORE = 500                      # шаблон сам с собой; ниже — скан негодный

# --- Самообучение базы (адаптивные шаблоны) ---
# При успешном проходе скан добавляется к шаблонам человека, если он несёт новую
# информацию (не почти копия уже сохранённого). Чужим он быть не может: при двух
# совпавших людях проход отклоняется (см. decide_access).
LEARN_DUP_SCORE = 800         # ≥ — почти копия существующего шаблона, не сохраняем
MAX_LEARNED_TEMPLATES = 10    # лимит «выученных» шаблонов на человека
# Неудачная попытка, после которой тот же человек прошёл в течение окна,
# тоже запоминается — это как раз «трудный» вариант прикладывания пальца.
RETRY_WINDOW_SEC = 60
RETRY_PAIR_SCORE = 2 * MATCH_THRESHOLD    # неудачный скан уверенно совпал с успешным
RETRY_MAX_PER_PASS = 2        # не больше 2 таких шаблонов за проход


# --- Хранение шаблонов ---------------------------------------------------------

def template_to_store(template: bytes) -> str:
    """Шаблон → строка для базы (шифруется приложением)."""
    return json.dumps({"v": FEATURE_VERSION, "zk": base64.b64encode(template).decode("ascii")})


def template_from_store(text: str) -> bytes | None:
    """Строка из базы → шаблон ZK; None для старых шаблонов (v4, список чисел)."""
    try:
        data = json.loads(text)
    except Exception:
        return None
    if isinstance(data, dict) and data.get("v") == FEATURE_VERSION and data.get("zk"):
        return base64.b64decode(data["zk"])
    return None


def encode_fingerprint_image(
    img: np.ndarray | None = None,
    template: bytes | None = None,
    image_path: str | None = None,
) -> dict[str, Any]:
    """Шаблон ZK для скана: готовый (template), из файла (image_path) или из массива (img)."""
    m = zk_sdk.matcher()
    if template:
        tpl = template
    elif image_path:
        tpl = m.extract_file(image_path)
    else:
        if img is None or getattr(img, "size", 0) == 0:
            raise ValueError("Пустое изображение")
        tpl = m.extract(img)
    if not tpl:
        raise ValueError("Плохое качество скана: палец не распознан. Приложите палец плотнее.")
    if m.match(tpl, tpl) < MIN_SELF_SCORE:
        raise ValueError("Плохое качество скана: мало деталей узора. Приложите палец плотнее и ровнее.")
    return {
        "template": tpl,
        "hash": hashlib.sha256(tpl).hexdigest(),
        "feature_vector": template_to_store(tpl),
        "feature_version": FEATURE_VERSION,
    }


def match_pair(t1: bytes, t2: bytes) -> int:
    """Сходство двух шаблонов 0–1000."""
    return zk_sdk.matcher().match(t1, t2)


def closest_score(probe: bytes, templates: list[bytes]) -> int:
    """Наибольшее сходство пробы с набором шаблонов."""
    m = zk_sdk.matcher()
    return max((m.match(probe, t) for t in templates), default=0)


# --- Решение о проходе -----------------------------------------------------------

def _deny(score: int, reason: str, error: str, candidate=None, **extra) -> dict[str, Any]:
    return {"access": False, "user_id": None, "score": score, "reason": reason, "error": error,
            "template_id": None, "candidate_user_id": candidate, **extra}


def decide_access(probe: bytes, matcher: "zk_sdk.ZKMatcher", owner: dict[int, int]) -> dict[str, Any]:
    """Поиск по всей базе ZK. owner: id шаблона → id человека.

    Пропуск, если лучший шаблон набрал ≥ MATCH_THRESHOLD и никто другой не совпал:
    второй совпавший человек означает путаницу — лучше отказ, чем пропуск не того.
    """
    if not len(matcher):
        return _deny(0, "empty_gallery", "В базе нет зарегистрированных отпечатков")
    fid, score = matcher.identify(probe)
    uid = owner.get(fid) if fid is not None else None
    if uid is None or score < MATCH_THRESHOLD:
        err = ("Неизвестный отпечаток: совпадений не найдено" if not score else
               f"Неизвестный отпечаток (сходство {score} < {MATCH_THRESHOLD}). Приложите палец ещё раз")
        return _deny(score, "below_threshold", err, candidate=uid)
    own = [f for f, u in owner.items() if u == uid]
    with matcher.excluding(own):
        fid2, score2 = matcher.identify(probe)
    uid2 = owner.get(fid2) if fid2 is not None else None
    if uid2 is not None and score2 >= MATCH_THRESHOLD:
        return _deny(score, "ambiguous",
                     f"Отпечаток совпал сразу с двумя людьми (сходство {score} и {score2}) — "
                     f"обратитесь к администратору", candidate=uid,
                     second_user_id=uid2, second_score=score2)
    return {"access": True, "user_id": uid, "score": score, "reason": "ok", "error": None,
            "template_id": fid, "candidate_user_id": uid, "second_score": score2}


def find_duplicate_owner(probe: bytes, matcher: "zk_sdk.ZKMatcher", owner: dict[int, int],
                         exclude_user: int | None = None) -> dict | None:
    """Чей это палец, если он уже есть в базе (кроме exclude_user).

    Нужен при регистрации: один палец на двух людей — и оба перестают проходить.
    """
    skip = [f for f, u in owner.items() if u == exclude_user] if exclude_user is not None else []
    with matcher.excluding(skip):
        fid, score = matcher.identify(probe)
    uid = owner.get(fid) if fid is not None else None
    if uid is not None and score >= MATCH_THRESHOLD:
        return {"user_id": uid, "score": score}
    return None


# --- Самообучение ----------------------------------------------------------------

def learning_decision(probe: bytes, user_templates: list[bytes], decision: dict) -> dict[str, Any]:
    """Стоит ли добавить успешный скан к шаблонам человека.

    Добавляем, если скан не почти копия уже сохранённого — иначе база забьётся
    одинаковыми сканами и ничему не научится.
    """
    if not decision.get("access"):
        return {"learn": False, "reason": "denied"}
    closest = closest_score(probe, user_templates)
    if closest >= LEARN_DUP_SCORE:
        return {"learn": False, "reason": "duplicate", "closest": closest}
    return {"learn": True, "reason": "ok", "closest": closest}


def retry_learnable(failed_probe: bytes, granted_probe: bytes) -> bool:
    """Неудачная попытка перед успешной: тот же ли это палец (уверенно)."""
    return match_pair(failed_probe, granted_probe) >= RETRY_PAIR_SCORE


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
