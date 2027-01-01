"""Is a complaint urgent? A small model gives a chance, and simple rules give staff the reason."""
import re

RULES = {
    "Possible fraud or theft": r"\b(fraud\w*|stolen|scam\w*|hacked|unauthori[sz]ed|without my permission|identity theft)\b",
    "May lose their home": r"\b(foreclos\w*|evict\w*|homeless)\b",
    "Cannot pay for basics": r"\b(can't (afford|pay)|no money for|buy food|pay (my )?rent)\b",
    "Locked out of their money": r"\b(account (is |was |has been )?(locked|frozen|closed)|(locked|froze) my account)\b",
}


def check(text):
    """Return a list of reasons. An empty list means not urgent."""
    text = text.lower().replace("\u2019", "'").replace("cannot", "can't")
    return [reason for reason, pattern in RULES.items() if re.search(pattern, text)]


def is_urgent(chance, reasons):
    """Urgent if the model is at least 50% sure, or at least 35% sure and a rule also found a reason."""
    return bool(chance >= 0.5 or (chance >= 0.35 and reasons))
