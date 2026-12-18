"""Search visible content only. No regex or SQL wildcard syntax in user input."""
import unicodedata


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", str(value or "")).casefold().split())


def values(item):
    if isinstance(item, dict):
        for value in item.values():
            yield from values(value)
    elif isinstance(item, (list, tuple)):
        for value in item:
            yield from values(value)
    elif item is not None:
        yield normalize(item)


def match_fields(query, fields, selected="All"):
    needle = normalize(query)
    for name, content in fields.items():
        if selected in ("All", name) and any(needle in text for text in values(content)):
            return name
    return None


def task_matches(task, query, label, today):
    date = task["due"]
    completed = task["status"] == "done"
    relative = ("No deadline" if not date else "Due today" if date == today else
                "Upcoming" if date > today else "" if completed else "Overdue")
    fields = [task["task"], task["meeting"], task["owner"], task["priority"],
              task["status"], "completed" if completed else "open", label, date,
              task["raw"].get("deadline"), relative]
    terms = normalize(query).split()
    return all(any(term in value for value in values(fields)) for term in terms)
