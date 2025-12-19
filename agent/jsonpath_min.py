# path: /agent/jsonpath_min.py

from typing import Any, List


class ResolveResult:
    """
    Ergebnisobjekt für JSONPath-Resolution.
    """
    __slots__ = ("exists", "value", "path")

    def __init__(self, exists: bool, value: Any = None, path: str | None = None):
        self.exists = exists
        self.value = value
        self.path = path

    def __bool__(self):
        return self.exists


def resolve(path: str, data: Any) -> ResolveResult:
    """
    Minimaler JSONPath-Resolver.

    Unterstützt AUSSCHLIESSLICH:
    - Absolute Pfade mit $
    - Dot-Notation: $.a.b.c
    - Listenzugriff: $.a.b[0].c

    Unterstützt NICHT:
    - Wildcards (*)
    - Filter ([?()])
    - Rekursion (..)
    - Slices
    - Union

    Verhalten:
    - Gibt ResolveResult(exists=False) bei jedem Fehler
    - Wirft keine Exceptions
    """

    if not path or not isinstance(path, str):
        return ResolveResult(False)

    if not path.startswith("$"):
        return ResolveResult(False)

    # Entferne führendes "$."
    tokens = path[1:]
    if tokens.startswith("."):
        tokens = tokens[1:]

    if not tokens:
        return ResolveResult(True, data, path)

    current = data
    remaining_path = "$"

    for part in tokens.split("."):
        if part == "":
            return ResolveResult(False)

        # Listenindex?
        if "[" in part:
            # z. B. signals[0]
            try:
                key, index_part = part.split("[", 1)
                index_str = index_part.rstrip("]")
                idx = int(index_str)
            except Exception:
                return ResolveResult(False)

            # Dict-Zugriff
            if key:
                if not isinstance(current, dict) or key not in current:
                    return ResolveResult(False)
                current = current[key]
                remaining_path += f".{key}"

            # Listen-Zugriff
            if not isinstance(current, list):
                return ResolveResult(False)
            if idx < 0 or idx >= len(current):
                return ResolveResult(False)

            current = current[idx]
            remaining_path += f"[{idx}]"

        else:
            # Normaler Dict-Zugriff
            if not isinstance(current, dict):
                return ResolveResult(False)
            if part not in current:
                return ResolveResult(False)

            current = current[part]
            remaining_path += f".{part}"

    return ResolveResult(True, current, remaining_path)
