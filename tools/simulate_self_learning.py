"""Симуляция: как самообучение базы влияет на процент проходов.

Генерирует синтетические «пальцы», регистрирует каждого по 3 скана
(аккуратно, как делает оператор), затем моделирует проходы через турникет:
человек прикладывает палец по-своему (сдвиг/поворот/нажим), каждый раз немного
иначе. Сравниваем прогон без обучения и с обучением, плюс попытки чужих пальцев.

    python tools/simulate_self_learning.py
    python tools/simulate_self_learning.py --users 15 --passes 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fp_match as fm  # noqa: E402

H, W = 375, 300


def make_finger(seed: int) -> dict:
    """Параметры уникального узора: поле фазы из плавных волн + завиток."""
    r = np.random.RandomState(seed)
    return {
        "angle": r.uniform(0, np.pi),
        "freq": r.uniform(0.085, 0.11),
        "waves": [(r.uniform(-1, 1, 2) * 0.03, r.uniform(0, 2 * np.pi), r.uniform(8, 25))
                  for _ in range(5)],
        "core": (r.uniform(0.3, 0.7) * W, r.uniform(0.3, 0.6) * H),
        "whorl": r.uniform(1.0, 3.0) * r.choice([-1, 1]),
    }


def render(f: dict, dx=0.0, dy=0.0, rot=0.0, press=1.0, noise=12.0, rng=None) -> np.ndarray:
    rng = rng or np.random
    ys, xs = np.indices((H, W)).astype(np.float32)
    # обратное преобразование: пиксель кадра -> координата на пальце
    cx, cy = W / 2, H / 2
    c, s = np.cos(rot), np.sin(rot)
    x0, y0 = xs - cx - dx, ys - cy - dy
    u = c * x0 + s * y0 + cx
    v = -s * x0 + c * y0 + cy
    a = f["angle"]
    phase = (u * np.cos(a) + v * np.sin(a)) * f["freq"] * 2 * np.pi
    for (k, ph, amp) in f["waves"]:
        phase += amp * np.sin(k[0] * u + k[1] * v + ph)
    phase += f["whorl"] * np.arctan2(v - f["core"][1], u - f["core"][0])
    img = 0.5 + 0.5 * np.cos(phase)
    # пятно контакта: эллипс, размер зависит от нажима
    mask = ((xs - cx - dx) / (W * 0.42 * press)) ** 2 + ((ys - cy - dy) / (H * 0.45 * press)) ** 2
    img *= np.clip(1.4 - mask, 0, 1)
    img = img * 200 + rng.normal(0, noise, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    return 255 - img


def enroll_scan(f, rng):
    return render(f, dx=rng.normal(0, 3), dy=rng.normal(0, 3), rot=rng.normal(0, 0.02),
                  press=rng.uniform(0.97, 1.03), rng=rng)


def gate_scan(f, habit, rng):
    """Проход: своя привычка + случайный разброс на каждой попытке."""
    return render(f, dx=habit[0] + rng.normal(0, 7), dy=habit[1] + rng.normal(0, 7),
                  rot=habit[2] + rng.normal(0, 0.05), press=rng.uniform(0.85, 1.05),
                  noise=rng.uniform(10, 22), rng=rng)


def encode(img):
    try:
        return fm.encode_fingerprint_image(img)["feature_vector"]
    except ValueError:
        return None


class Gallery:
    """Та же логика, что в app.py, только в памяти."""

    def __init__(self, learn: bool):
        self.learn = learn
        self.tpl: list[dict] = []   # {id, uid, vec, source, hits, t}
        self.next_id = 1
        self.denies: list[dict] = []
        self.clock = 0

    def add(self, uid, vec, source):
        self.tpl.append({"id": self.next_id, "uid": uid, "vec": vec, "source": source,
                         "hits": 0, "t": self.clock})
        self.next_id += 1
        learned = [t for t in self.tpl if t["uid"] == uid and t["source"] == "learned"
                   and t["id"] != self.next_id - 1]
        while len(learned) + 1 > fm.MAX_LEARNED_TEMPLATES:
            victim = fm.pick_template_to_evict(
                [{"id": t["id"], "hits": t["hits"], "last_matched": f"{t['t']:09d}"} for t in learned])
            self.tpl = [t for t in self.tpl if t["id"] != victim]
            learned = [t for t in learned if t["id"] != victim]

    def auth(self, vec):
        self.clock += 1
        d = fm.decide_access(vec, [(t["uid"], t["vec"], t["id"]) for t in self.tpl])
        if not self.learn:
            return d
        if d["access"]:
            uid = d["user_id"]
            for t in self.tpl:
                if t["id"] == d["template_id"]:
                    t["hits"] += 1
                    t["t"] = self.clock
            known = [t["vec"] for t in self.tpl if t["uid"] == uid]
            if fm.learning_decision(vec, known, d)["learn"]:
                self.add(uid, vec, "learned")
                known.append(vec)
            retried = 0
            for x in reversed([x for x in self.denies if x["uid"] == uid]):
                if retried >= fm.RETRY_MAX_PER_PASS:
                    break
                if fm.retry_learnable(x["vec"], x["score"], vec, x.get("margin")):
                    self.add(uid, x["vec"], "learned")
                    retried += 1
            self.denies = [x for x in self.denies if x["uid"] != uid]
        elif d.get("candidate_user_id"):
            self.denies = (self.denies + [{"vec": vec, "uid": d["candidate_user_id"], "margin": d.get("margin"),
                                           "score": d["score"]}])[-20:]
        return d


def run(learn: bool, n_users: int, n_passes: int, seed: int):
    rng = np.random.RandomState(seed)
    fingers = [make_finger(1000 + i) for i in range(n_users)]
    habits = [(rng.normal(0, 14), rng.normal(0, 14), rng.normal(0, 0.12)) for _ in range(n_users)]
    g = Gallery(learn)
    for uid, f in enumerate(fingers, start=1):
        n = 0
        while n < fm.ENROLL_SAMPLES:
            v = encode(enroll_scan(f, rng))
            if v is not None:
                g.add(uid, v, "enroll")
                n += 1

    first_try = {"early": [0, 0], "late": [0, 0]}
    wrong = 0
    for p in range(n_passes):
        phase = "early" if p < n_passes // 3 else "late"
        for uid, f in enumerate(fingers, start=1):
            ok_first = False
            for attempt in range(3):          # человек пробует до 3 раз
                v = encode(gate_scan(f, habits[uid - 1], rng))
                if v is None:
                    continue
                d = g.auth(v)
                if d["access"] and d["user_id"] != uid:
                    wrong += 1
                if d["access"] and d["user_id"] == uid:
                    ok_first = attempt == 0
                    break
            first_try[phase][0] += int(ok_first)
            first_try[phase][1] += 1

    # чужие пальцы (не зарегистрированы)
    impostor_ok = 0
    n_imp = n_users * 5
    for i in range(n_imp):
        f = make_finger(90_000 + i)
        v = encode(gate_scan(f, (0, 0, 0), rng))
        if v is not None:
            d = fm.decide_access(v, [(t["uid"], t["vec"], t["id"]) for t in g.tpl])
            impostor_ok += int(d["access"])
    learned = sum(t["source"] == "learned" for t in g.tpl)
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
