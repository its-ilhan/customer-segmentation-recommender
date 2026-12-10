"""Product recommender for the customer segmentation project.

For each customer it:
  1. scores each product category by blending the customer's own spending
     with the typical spending of their segment
  2. matches product price tiers to the customer's income
  3. boosts discounted products for customers who like deals
  4. returns the top N products, at most one per category, with a reason
"""
import pandas as pd

CATEGORIES = ["Wines", "Fruits", "Meat", "Fish", "Sweets", "Gold"]

OWN_WEIGHT = 0.7       # how much the customer's own spending counts
SEGMENT_WEIGHT = 0.3   # how much "people like you" counts
DEAL_BOOST = 1.3       # extra weight for discounted products for deal lovers
DEAL_THRESHOLD = 3     # this many deal purchases or more = deal lover

TIER_ORDER = ["budget", "mid", "premium"]


def income_tier(income):
    """Map yearly income to the price tier we should mostly recommend."""
    if income < 40000:
        return "budget"
    if income < 70000:
        return "mid"
    return "premium"


def tier_match(product_tier, customer_tier):
    """1.0 for the right tier, 0.5 for one step away, 0 for two steps away."""
    gap = abs(TIER_ORDER.index(product_tier) - TIER_ORDER.index(customer_tier))
    return {0: 1.0, 1: 0.5}.get(gap, 0.0)


def spend_shares(spending):
    """Turn spending amounts into shares that add up to 1."""
    total = spending.sum()
    if total == 0:
        return spending * 0
    return spending / total


def segment_profiles(customers):
    """Average spending share per category for each segment."""
    shares = customers[CATEGORIES].div(customers[CATEGORIES].sum(axis=1), axis=0).fillna(0)
    shares["Segment"] = customers["Segment"]
    return shares.groupby("Segment")[CATEGORIES].mean()


def category_scores(customer, profiles):
    """How much this customer probably likes each category (adds up to 1)."""
    own = spend_shares(customer[CATEGORIES].astype(float))
    segment = profiles.loc[customer["Segment"]]
    if own.sum() == 0:                      # never bought anything: rely on the segment
        return segment
    return OWN_WEIGHT * own + SEGMENT_WEIGHT * segment


def recommend(customer, products, profiles, n=3):
    """Return the top n products for one customer as a DataFrame."""
    cat_scores = category_scores(customer, profiles)
    tier = income_tier(customer["Income"])
    deal_lover = customer["NumDealsPurchases"] >= DEAL_THRESHOLD

    scored = products.copy()
    scored["score"] = scored["category"].map(cat_scores) * scored["tier"].apply(tier_match, args=(tier,))
    if deal_lover:
        scored.loc[scored["on_deal"], "score"] *= DEAL_BOOST
    scored = scored[scored["score"] > 0].sort_values("score", ascending=False)

    # best product in each category first, so the picks are varied
    picks = scored.drop_duplicates("category").head(n)
    if len(picks) < n:                       # not enough categories: fill with the next best
        rest = scored.drop(picks.index).head(n - len(picks))
        picks = pd.concat([picks, rest])

    picks = picks.copy()
    picks["reason"] = [reason(customer, row, deal_lover) for _, row in picks.iterrows()]
    return picks[["product_id", "name", "category", "tier", "price", "on_deal", "score", "reason"]]


def reason(customer, product, deal_lover):
    """A short, human sentence explaining why this product was picked."""
    cat = product["category"]
    if customer[cat] > 0 and customer[cat] >= customer[CATEGORIES].max() * 0.3:
        text = f"Because you enjoy our {cat.lower()}"
    else:
        text = f"Popular with {customer['Segment']} like you"
    if deal_lover and product["on_deal"]:
        text += ", and it's on sale right now"
    return text
