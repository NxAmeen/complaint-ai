"""Tried on 1 Jan 2027 and NOT used: it scored lower than src/urgency.py. See urgency_claude_200.json."""
"""Is a complaint urgent? Simple rules, so staff can see the reason.
The word "fraud" alone is not enough: many people use it for any bad service."""
import re

GAP = r"(\w+ ){0,3}"  # allows up to 3 other words in between
NOT = r"(did not|didn't|never|have not|haven't)"
# What was taken or used without permission
ACTION = r"(transactions?|charges?|transfers?|withdrawals?|purchases?|payments?|debits?|accounts?|activity)"

RULES = {
    "Possible fraud or theft": [
        r"stole|stolen|hacked|scam(med|mer|mers)?|identity theft|identity fraud",
        r"without my (knowledge|permission|consent|authori[sz]ation)",
        rf"(unauthori[sz]ed|fraudulent|fraud) {GAP}{ACTION}",
        rf"{NOT} (authori[sz]e|initiate|make) {GAP}{ACTION}",
    ],
    "Account they never opened": [
        rf"{NOT} (open|opened|apply|applied)",
        rf"opened {GAP}(in|under|using|with) my (name|information|identity)",
    ],
    "May lose their home or car": [
        r"foreclos\w*|evict\w*|homeless",
        rf"(threat\w*|avoid|prevent|facing|stop|trying to) {GAP}(repossess\w*|repo)",
    ],
    "Cannot pay for basics": [
        rf"(can't|unable to) (afford|pay|buy) {GAP}(rent|bills|food|groceries|medicine|medication|diapers)",
        r"no money for|buy food|pay (my )?rent",
    ],
    "Cannot reach their money": [
        r"account (is |was |has been )?(locked|frozen|restricted)",
        r"(locked|froze|restricted) my (account|money|funds)",
        rf"(can't|unable to|not able to) (access|use|withdraw|transfer) {GAP}(money|funds|account|card|cash)",
        rf"(holding|withholding|hold on) {GAP}(money|funds|deposits?|paycheck)",
        rf"(money|funds) {GAP}(frozen|held)",
        rf"(will not|won't|refus\w*) {GAP}(release|return|send|give) {GAP}my (money|funds)",
    ],
    "Money is missing": [
        rf"(deposit|transfer|money|funds) {GAP}(missing|disappeared|never credited|never posted|not credited|never received)",
        r"(missing|lost) (\w+ )?(deposit|funds|money)",
    ],
}


def check(text):
    """Return a list of reasons. An empty list means not urgent."""
    text = text.lower().replace("\u2019", "'").replace("can not", "can't").replace("cannot", "can't")
    reasons = []
    for reason, patterns in RULES.items():
        # \b means the edge of a word, so "repo" does not match "report"
        if any(re.search(rf"\b({pattern})\b", text) for pattern in patterns):
            reasons.append(reason)
    return reasons
