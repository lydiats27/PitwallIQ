import re
import unicodedata
from difflib import get_close_matches


def normalize(text):
    """Lowercase and strip accents so 'Pérez' matches 'perez'."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower()


# Question vocabulary that must never be mistaken for a surname
COMMON_WORDS = {
    "most", "best", "top", "race", "races", "grand", "prix", "season", "points", "point",
    "wins", "win", "won", "podium", "podiums", "champion", "champions", "world", "team",
    "teams", "year", "years", "career", "driver", "drivers", "who", "what", "which", "how",
    "many", "tell", "about", "compare", "versus", "finish", "finished", "first", "last",
    "lap", "laps", "pole", "qualifying", "title", "titles", "than", "with", "from",
    "have", "does", "did", "highest", "ranking",
}

COMPARE = re.compile(r"\b(compare|compared|vs|versus|better than|head to head|head-to-head)\b")
RANKING = re.compile(r"\b(most|top|highest|best|leading|ranking|all-time|all time|greatest)\b")
TEAM_WORDS = re.compile(r"\b(team|teams|constructor|constructors)\b")
METRICS = {"win": "wins", "won": "wins", "podium": "podiums", "point": "points"}


class EntityFinder:
    def __init__(self, results):
        self.first_year = int(results["year"].min())
        self.last_year = int(results["year"].max())

        # Drivers: full names, plus surnames (a shared surname goes to the driver
        # with the most race entries, e.g. "Schumacher" -> Michael)
        entries = results.groupby("driver_name").size()
        self.full_patterns = [
            (re.compile(rf"\b{re.escape(normalize(n))}\b"), n) for n in entries.index
        ]
        best = {}
        for name, count in entries.items():
            surname = normalize(name).split()[-1]
            if len(surname) < 4 or surname in COMMON_WORDS:
                continue
            if surname not in best or count > entries[best[surname]]:
                best[surname] = name
        self.surnames = best
        self.surname_keys = list(best)

        # Constructors: full name, plus the name without " F1 Team"
        keys = {}
        for n in results["constructor_name"].dropna().unique():
            k = normalize(n)
            keys[k] = n
            keys[k.replace(" f1 team", "")] = n
        self.constructor_patterns = sorted(
            [(re.compile(rf"\b{re.escape(k)}\b"), n, len(k)) for k, n in keys.items() if len(k) >= 4],
            key=lambda x: -x[2],  # longest first so "team lotus" wins over "lotus"
        )

    @staticmethod
    def _mask(text, m):
        return text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]

    def find_constructors(self, text):
        found = {}
        for pattern, name, _ in self.constructor_patterns:
            m = pattern.search(text)
            if m:
                found[name] = m.start()
                text = self._mask(text, m)
        ordered = [n for n, _ in sorted(found.items(), key=lambda x: x[1])]
        return ordered, text  # masked text, so "Williams" isn't also read as a driver

    def find_drivers(self, text):
        found = {}
        for pattern, name in self.full_patterns:
            m = pattern.search(text)
            if m:
                found[name] = m.start()
                text = self._mask(text, m)

        for m in re.finditer(r"[a-z0-9]+", text):
            word = m.group()
            if word in COMMON_WORDS:
                continue
            name = self.surnames.get(word)
            if name is None and len(word) >= 6:  # typo tolerance, e.g. "Verstapen"
                close = get_close_matches(word, self.surname_keys, n=1, cutoff=0.85)
                if close:
                    name = self.surnames[close[0]]
            if name and name not in found:
                found[name] = m.start()
        return [n for n, _ in sorted(found.items(), key=lambda x: x[1])]


def route(question, finder):
    text = normalize(question)
    constructors, masked = finder.find_constructors(text)
    drivers = finder.find_drivers(masked)
    years = [int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", text)]

    plan = {"intent": "lookup", "drivers": drivers, "constructors": constructors,
            "years": years, "metric": None, "n": 5}

    if any(y < finder.first_year or y > finder.last_year for y in years):
        plan["intent"] = "out_of_range"
        return plan

    if len(drivers) >= 2 and COMPARE.search(text):
        plan["intent"] = "compare"
        return plan

    metric = next((m for key, m in METRICS.items() if key in text), None)
    if RANKING.search(text) and metric and not drivers and not constructors:
        if TEAM_WORDS.search(text):
            plan["intent"] = "unsupported"  # constructor rankings aren't built yet
            return plan
        plan["intent"] = "ranking"
        plan["metric"] = metric
        m = re.search(r"\btop (\d+)\b", text)
        plan["n"] = max(1, min(int(m.group(1)), 50)) if m else 5
    return plan