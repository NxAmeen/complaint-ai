"""Is a complaint urgent? Simple rules, so staff can see the reason."""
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
