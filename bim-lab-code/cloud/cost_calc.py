"""Калькулятор стоимости облачных GPU-лаб (глава 00, облачный GPU-стенд).

    python cloud/cost_calc.py                          # все GPU-лабы курса × провайдеры, итог бюджета
    python cloud/cost_calc.py --lab 10.3               # одна лаба
    python cloud/cost_calc.py --gpu RTX5090 --hours 3  # произвольный расчёт
    python cloud/cost_calc.py --prices                 # таблица цен с датой и источниками
    python cloud/cost_calc.py --exclude vastai         # без маркетплейса (данные клиента, прод)

Цены — в cloud/prices.yaml (снимок с датой и URL), лабы — в cloud/labs.yaml.
Стоимость = часы × цена GPU-часа + постоянный том (ГБ × $/ГБ-мес × часы / 730).
Цена null в prices.yaml означает «нет данных»: такая ячейка печатается как «—» и не участвует в минимуме.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
HOURS_PER_MONTH = 730          # так считают помесячные тарифы хранения (Nebius: 2 628 000 с ≈ 730 ч)


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class Quote:
    provider: str
    gpu: str
    hours: float
    gpu_cost: float | None
    storage_cost: float
    variant: str = ""

    @property
    def total(self) -> float | None:
        return None if self.gpu_cost is None else round(self.gpu_cost + self.storage_cost, 2)


def price(prices: dict, provider: str, gpu: str) -> float | None:
    if gpu not in prices["gpu_classes"]:
        raise KeyError(f"неизвестный класс GPU {gpu!r}; есть: {', '.join(prices['gpu_classes'])}")
    entry = prices["providers"][provider]["gpus"].get(gpu) or {}
    return entry.get("price")


def quote(prices: dict, provider: str, gpu: str, hours: float, volume_gb: float = 0) -> Quote:
    p = price(prices, provider, gpu)
    prov = prices["providers"][provider]
    sp = prov.get("storage_gb_month") or 0.0
    storage = round(volume_gb * sp * hours / HOURS_PER_MONTH, 2)
    return Quote(provider, gpu, hours, None if p is None else round(p * hours, 2), storage,
                 (prov["gpus"].get(gpu) or {}).get("variant", ""))


def cheapest(quotes: list[Quote]) -> Quote | None:
    known = [q for q in quotes if q.total is not None]
    return min(known, key=lambda q: q.total) if known else None


def lab_quotes(prices: dict, lab: dict, which: str = "gpu_rec") -> list[Quote]:
    out = []
    for prov, info in prices["providers"].items():
        q = quote(prices, prov, lab[which], lab["hours"], lab.get("volume_gb", 0))
        vm_ok = info.get("vm_capable", True) and lab[which] in info.get("vm_gpus", [lab[which]])
        if lab.get("needs_vm") and not vm_ok:
            q.gpu_cost, q.variant = None, "нужна VM (Docker Compose/Kubernetes): у провайдера нет VM с этой GPU"
        out.append(q)
    return out


def fmt(v: float | None) -> str:
    return "—" if v is None else f"${v:,.2f}"


def table_labs(prices: dict, labs: list[dict]) -> str:
    provs = list(prices["providers"])
    head = f"{'лаба':9} {'GPU (рек.)':10} {'ч':>4}  " + "  ".join(f"{prices['providers'][p]['title'][:12]:>12}"
                                                              for p in provs) + "   минимум"
    rows = [head, "-" * len(head)]
    tot_min = {"required": 0.0, "optional": 0.0}
    tot_min_gpu = {"required": 0.0, "optional": 0.0}
    for lab in labs:
        qs = lab_quotes(prices, lab)
        best = cheapest(qs)
        mark = "*" if lab.get("status") == "placeholder" else (" " if not lab.get("optional") else "°")
        rows.append(f"{lab['id']:8}{mark} {lab['gpu_rec']:10} {lab['hours']:>4g}  "
                    + "  ".join(f"{fmt(q.total):>12}" for q in qs)
                    + (f"   {fmt(best.total)} {prices['providers'][best.provider]['title']}" if best else "   —"))
        # бюджет-минимум: самый дешёвый провайдер на минимальном классе GPU
        bmin = cheapest(lab_quotes(prices, lab, "gpu_min")) or best   # нет минимального класса → рекомендуемый
        key = "optional" if lab.get("optional") else "required"
        if best:
            tot_min[key] += best.total
        if bmin:
            tot_min_gpu[key] += bmin.total
    rows.append("-" * len(head))
    rows.append(f"итого обязательные лабы: {fmt(round(tot_min['required'], 2))} на рекомендуемых GPU, "
                f"{fmt(round(tot_min_gpu['required'], 2))} на минимальных; "
                f"по желанию (°): {fmt(round(tot_min['optional'], 2))} / {fmt(round(tot_min_gpu['optional'], 2))}")
    rows.append("* — оценка-заглушка, уточнит автор главы; ° — лаба по желанию; "
                "— — нет опубликованной цены или провайдер не подходит (needs_vm)")
    return "\n".join(rows)


def table_prices(prices: dict) -> str:
    provs = list(prices["providers"])
    head = f"{'GPU':10} {'VRAM':>5} {'CC':>5}  " + "  ".join(f"{prices['providers'][p]['title'][:12]:>12}" for p in provs)
    rows = [f"Цены за 1 GPU-час, on-demand, снимок {prices['meta']['date']}", head, "-" * len(head)]
    for g, info in prices["gpu_classes"].items():
        rows.append(f"{g:10} {info['vram_gib']:>4}G {info['cc']:>5}  "
                    + "  ".join(f"{fmt(price(prices, p, g)):>12}" for p in provs))
    rows.append("\nисточники:")
    rows += [f"  {prices['providers'][p]['title']}: {prices['providers'][p]['source']}" for p in provs]
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prices-file", type=Path, default=HERE / "prices.yaml")
    ap.add_argument("--labs-file", type=Path, default=HERE / "labs.yaml")
    ap.add_argument("--lab", help="id лабы из labs.yaml, например 10.3")
    ap.add_argument("--gpu", help="класс GPU из prices.yaml, например RTX5090")
    ap.add_argument("--hours", type=float, help="часы аренды (для --gpu)")
    ap.add_argument("--volume-gb", type=float, default=0, help="постоянный том, ГБ (для --gpu)")
    ap.add_argument("--prices", action="store_true", help="показать таблицу цен")
    ap.add_argument("--exclude", nargs="*", default=[], help="исключить провайдеров (ключи из prices.yaml)")
    a = ap.parse_args(argv)
    prices = load_yaml(a.prices_file)
    for key in a.exclude:
        if key not in prices["providers"]:
            ap.error(f"нет провайдера {key!r}; есть: {', '.join(prices['providers'])}")
        del prices["providers"][key]
    labs = load_yaml(a.labs_file)["labs"]

    if a.prices:
        print(table_prices(prices))
        return 0
    if a.gpu:
        if a.hours is None:
            ap.error("--gpu требует --hours")
        for prov in prices["providers"]:
            q = quote(prices, prov, a.gpu, a.hours, a.volume_gb)
            print(f"{prices['providers'][prov]['title']:16} {fmt(q.total):>10}   {q.variant}")
        return 0
    if a.lab:
        lab = next((x for x in labs if x["id"] == a.lab), None)
        if lab is None:
            print(f"лаба {a.lab!r} не найдена; есть: {', '.join(x['id'] for x in labs)}", file=sys.stderr)
            return 1
        print(f"Лаба {lab['id']}: {lab['title']}\n{lab['hours']:g} ч, том {lab.get('volume_gb', 0)} ГБ, "
              f"образ {lab['image']}")
        for which in ("gpu_min", "gpu_rec"):
            print(f"\n{'минимум' if which == 'gpu_min' else 'рекомендуется'}: {lab[which]}")
            for q in lab_quotes(prices, lab, which):
                print(f"  {prices['providers'][q.provider]['title']:16} {fmt(q.total):>9}   {q.variant}")
        return 0
    print(f"Цены: снимок {prices['meta']['date']} ({prices['meta']['unit']}); часы — из labs.yaml\n")
    print(table_labs(prices, labs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
