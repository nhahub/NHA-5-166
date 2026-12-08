import random
import re
from datetime import date, timedelta


def ordinal(n):
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def random_date(start_year=2023, end_year=2026):
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)
    return start + timedelta(days=random.randint(0, (end - start).days))


def fmt_date(d=None):
    d = d or random_date()
    month = d.strftime("%B")
    mon = d.strftime("%b")
    options = [
        f"{d.day:02d}/{d.month:02d}/{d.year}",
        f"{month} {d.day}, {d.year}",
        f"{ordinal(d.day)} of {month} {d.year}",
        f"{d.day} {month} {d.year}",
        f"{d.year}-{d.month:02d}-{d.day:02d}",
        f"{mon} {d.day}, {d.year}",
        f"{d.day:02d}-{mon}-{d.year}",
        f"{month} {ordinal(d.day)}, {d.year}",
    ]
    return random.choice(options)


def year():
    return str(random.randint(2012, 2026))


def ref(kind="generic"):
    prefixes = {
        "invoice": ["INV"],
        "po": ["PO", "ORD"],
        "email": ["REF", "CASE", "TKT"],
        "generic": ["REF", "ORD", "INV", "PO"],
    }
    p = random.choice(prefixes.get(kind, prefixes["generic"]))
    style = random.randint(0, 4)
    if style == 0:
        return f"{p}-{random.randint(10000, 99999)}"
    if style == 1:
        return f"{p}-{year()}-{random.randint(1, 9999):04d}"
    if style == 2:
        return f"{p}#{random.randint(1000, 9999)}"
    if style == 3:
        return f"{p}/{year()}/{random.randint(1, 99999):05d}"
    return f"{p}{random.randint(100000, 999999)}"


def money_parts(low=500, high=250000):
    cur = random.choice(["EGP", "USD", "EUR", "SAR"])
    amount = random.randint(low, high)
    if random.random() < 0.4:
        value = f"{amount:,}.{random.randint(0, 99):02d}"
    else:
        value = f"{amount:,}"
    if cur == "USD" and random.random() < 0.4:
        return [("$" + value, False)]
    if random.random() < 0.7:
        return [(cur, True), (" ", False), (value, False)]
    return [(value, False), (" ", False), (cur, True)]


def money(low=500, high=250000):
    return "".join(text for text, _ in money_parts(low, high))


def quantity():
    return random.randint(1, 100)


def phone():
    d = random.choice("0125")
    styles = [
        f"+20 1{d} {random.randint(1000, 9999)} {random.randint(1000, 9999)}",
        f"01{d}{random.randint(10000000, 99999999)}",
        f"+20 2 {random.randint(2000, 3999)} {random.randint(1000, 9999)}",
    ]
    return random.choice(styles)


def email(name, company):
    parts = name.lower().split()
    local = random.choice([".".join(parts), parts[0], parts[0][0] + parts[-1]])
    local = re.sub(r"[^a-z0-9.]", "", local)
    domain = re.sub(r"[^a-z0-9]", "", company.lower())
    return f"{local}@{domain}{random.choice(['.com', '.com.eg'])}"