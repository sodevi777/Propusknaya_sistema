# Copyright (c) 2026 @sodevi777 — Все права защищены (All Rights Reserved).
# Проект: Пропускная система университета. Несанкционированное копирование и распространение запрещены.
"""Симуляция: как самообучение базы влияет на процент проходов (алгоритм ZK).

Генерирует реалистичные синтетические пальцы (с окончаниями и развилками гребней —
их распознаёт алгоритм ZK), регистрирует каждого по 3 скана (аккуратно, как делает
оператор), затем моделирует проходы через турникет: человек прикладывает палец
по-своему (сдвиг, поворот, неполный контакт), каждый раз немного иначе.
Сравниваем прогон без обучения и с обучением, плюс попытки незарегистрированных пальцев.

Нужна libzkfp.dll (папка sdk\\).

    python tools/simulate_self_learning.py
    python tools/simulate_self_learning.py --users 15 --passes 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fp_match as fm  # noqa: E402
import zk_sdk  # noqa: E402
from scanner import synthetic_capture  # noqa: E402


def enroll_scan(seed, rng):
    return synthetic_capture(seed, rng, dx=rng.normal(0, 4), dy=rng.normal(0, 4),
                             rot=rng.normal(0, 0.03), press=rng.uniform(0.97, 1.03), noise=10)


def gate_scan(seed, habit, rng):
    """Проход: своя привычка + разброс; часто палец касается только частью."""
    return synthetic_capture(seed, rng, dx=habit[0] + rng.normal(0, 10), dy=habit[1] + rng.normal(0, 10),
                             rot=habit[2] + rng.normal(0, 0.1), press=rng.uniform(0.35, 0.6),
                             noise=rng.uniform(10, 30))


def template(img):
    try:
        return fm.encode_fingerprint_image(img)["template"]
    except ValueError:
        return None


class Gallery:
    """Та же логика, что в app.py, только в памяти."""

    def __init__(self, learn: bool):
        self.learn = learn
        self.m = zk_sdk.matcher()   # кэш ZK один на процесс — очищаем перед прогоном
        self.m.clear()
        self.tpl: dict[int, dict] = {}   # id -> {uid, t, source, hits, clock}
        self.next_id = 1
        self.denies: list[bytes] = []
        self.clock = 0

    @property
    def owner(self):
        return {i: v["uid"] for i, v in self.tpl.items()}

    def add(self, uid, t, source):
        tid = self.next_id
        self.next_id += 1
        self.tpl[tid] = {"uid": uid, "t": t, "source": source, "hits": 0, "clock": self.clock}
        self.m.add(tid, t)
        if source != "learned":
            return
        learned = [i for i, v in self.tpl.items() if v["uid"] == uid and v["source"] == "learned" and i != tid]
        while len(learned) + 1 > fm.MAX_LEARNED_TEMPLATES:
            victim = fm.pick_template_to_evict(
                [{"id": i, "hits": self.tpl[i]["hits"], "last_matched": f"{self.tpl[i]['clock']:09d}"} for i in learned])
            self.m.remove(victim)
            del self.tpl[victim]
            learned.remove(victim)

    def auth(self, t):
        self.clock += 1
        d = fm.decide_access(t, self.m, self.owner)
        if not self.learn:
            return d
        if d["access"]:
            uid = d["user_id"]
            self.tpl[d["template_id"]]["hits"] += 1
            self.tpl[d["template_id"]]["clock"] = self.clock
            known = [v["t"] for v in self.tpl.values() if v["uid"] == uid]
            plan = []
            if fm.learning_decision(t, known, d)["learn"]:
                plan.append(t)
                known.append(t)
            retried = 0
            for x in reversed(self.denies):
                if retried >= fm.RETRY_MAX_PER_PASS:
                    break
                if fm.retry_learnable(x, t) and fm.closest_score(x, known) < fm.LEARN_DUP_SCORE \
                        and not fm.find_duplicate_owner(x, self.m, self.owner, exclude_user=uid):
                    plan.append(x)
                    known.append(x)
                    retried += 1
            self.denies = [x for x in self.denies if not fm.retry_learnable(x, t)]
            for x in plan:
                self.add(uid, x, "learned")
        else:
            self.denies = (self.denies + [t])[-20:]
        return d


def run(learn: bool, n_users: int, n_passes: int, seed: int):
    rng = np.random.RandomState(seed)
    seeds = [1000 + i for i in range(n_users)]
    habits = [(rng.normal(0, 25), rng.normal(0, 25), rng.normal(0, 0.25)) for _ in range(n_users)]
    g = Gallery(learn)
    for uid, s in enumerate(seeds, start=1):
        enroll_tpls = []
        while len(enroll_tpls) < fm.ENROLL_SAMPLES:
            t = template(enroll_scan(s, rng))
            if t is not None:
                enroll_tpls.append(t)
        if len(enroll_tpls) >= 3:
            merged = g.m.merge(*enroll_tpls[:3])
            if merged:
                g.add(uid, merged, "enroll")
        for t in enroll_tpls:
            g.add(uid, t, "enroll")

    first_try = {"early": [0, 0], "late": [0, 0]}
    wrong = 0
    for p in range(n_passes):
        phase = "early" if p < n_passes // 3 else "late"
        for uid, s in enumerate(seeds, start=1):
            ok_first = False
            for attempt in range(3):          # человек пробует до 3 раз
                t = template(gate_scan(s, habits[uid - 1], rng))
                if t is None:
                    continue
                d = g.auth(t)
                if d["access"] and d["user_id"] != uid:
                    wrong += 1
                if d["access"] and d["user_id"] == uid:
                    ok_first = attempt == 0
                    break
            first_try[phase][0] += int(ok_first)
            first_try[phase][1] += 1

    impostor_ok, n_imp = 0, n_users * 5
    for i in range(n_imp):
        t = template(gate_scan(90_000 + i, (0, 0, 0), rng))
        if t is not None:
            impostor_ok += int(fm.decide_access(t, g.m, g.owner)["access"])
    learned = sum(v["source"] == "learned" for v in g.tpl.values())
    return first_try, wrong, impostor_ok, n_imp, learned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--passes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    pct = lambda x: f"{100 * x[0] / max(1, x[1]):5.1f}%"
    for learn in (False, True):
        t0 = time.time()
        ft, wrong, imp, n_imp, learned = run(learn, a.users, a.passes, a.seed)
        print(f"\n=== {'С самообучением' if learn else 'Без самообучения'} "
              f"({a.users} чел. × {a.passes} проходов, {time.time() - t0:.0f} c) ===")
        print(f"  проход с 1-й попытки, первая треть: {pct(ft['early'])}")
        print(f"  проход с 1-й попытки, остальное:    {pct(ft['late'])}")
        print(f"  пропущен не тот человек:            {wrong}")
        print(f"  чужой палец пропущен:               {imp} из {n_imp}")
        print(f"  выучено шаблонов:                   {learned}")


if __name__ == "__main__":
    main()
