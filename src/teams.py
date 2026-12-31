"""Which team should handle each type of complaint?"""

# The first word found in the product name decides the team
TEAMS = {
    "credit card": "Cards team",
    "prepaid": "Cards team",
    "credit report": "Credit reporting team",
    "debt": "Collections team",
    "mortgage": "Mortgage team",
    "checking": "Accounts team",
    "savings": "Accounts team",
    "money transfer": "Payments team",
    "loan": "Loans team",
    "lease": "Loans team",
}


def team_for(product):
    for word, team in TEAMS.items():
        if word in product.lower():
            return team
    return "General support team"
