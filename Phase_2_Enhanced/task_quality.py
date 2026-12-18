"""Conservative task quality checks. Never globally merge independent meetings."""
import re

_VAGUE = re.compile(
    r"^(?:(?:i|we|they)\s+(?:estimate[ds]?|estimated|expect(?:ed)?)\s+(?:that\s+)?)?"
    r"(?:(?:it|this|that|everything)\s+)?(?:will|should|would|may|is expected to)\s+"
    r"(?:be\s+)?(?:completed|finished|done|ready)\s*(?:(?:by|on|before|around|in)\s+.*|soon|later)?[.!?]*$",
    re.I,
)

def vague_status_update(text):
    # The subject/action is absent: a forecast is not an actionable commitment.
    text = " ".join(str(text or "").strip().split())
    return bool(_VAGUE.fullmatch(text))

def reviewable_task(task):
    raw = task.get("raw", {})
    return (task.get("mid") is not None and task.get("status") == "pending"
            and raw.get("source") != "manual" and not raw.get("updated_at")
            and not raw.get("notes") and not raw.get("description")
            and vague_status_update(task.get("task")))
