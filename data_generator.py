"""
Synthetic Data Generator (Advanced Macroeconomic Edition).

Generates 5,000 realistic financial purchase scenarios mapped to 4 recommendation classes:
- 0: Reject (Debt breach, insolvency, or poor utility)
- 1: Buy Outright (Comfortably affordable within monthly free cash flow)
- 2: Save Up / Cooling-Off (Impulse buy risk / needs 72-hour delay)
- 3: Finance via Safe EMI (Essential high-utility asset within 20% DTI limit)

Includes:
- Dynamic category-specific depreciation curves
- Time Value of Money (TVM) Present Value calculations
- Strict Cash Reserve Logic with 7% behavioral fuzziness (simulating 0% APR promos / liquidity hoarding)
"""

import numpy as np
import pandas as pd
from typing import Optional
from advisor import (
    calculate_dynamic_resale_value,
    calculate_financing_cost,
    calculate_tvm_tco,
    calculate_dti_and_cashflow,
)

CATEGORIES = [
    "Electronics",
    "Fitness",
    "Furniture",
    "Fashion",
    "Appliances",
    "Vehicles",
    "Hobbies",
]


def generate_synthetic_data(
    num_samples: int = 5000,
    random_seed: int = 42,
    output_path: Optional[str] = "synthetic_purchases.csv",
) -> pd.DataFrame:
    """
    Generate synthetic purchase records with realistic income distributions,
    category depreciation curves, utility indicators, and mapped economic decision classes.
    """
    np.random.seed(random_seed)

    # 1. Financial Profile Generation
    # Monthly income: log-normal distribution around 65k
    monthly_income = np.random.lognormal(mean=10.95, sigma=0.55, size=num_samples)
    monthly_income = np.clip(monthly_income, 20000, 300000).round(-2)

    # Fixed expenses: 35% to 65% of monthly income
    expense_ratio = np.random.uniform(0.35, 0.65, size=num_samples)
    fixed_expenses = (monthly_income * expense_ratio).round(-2)

    # Existing EMIs: 0% to 25% of monthly income
    emi_ratio = np.random.beta(a=1.5, b=5.0, size=num_samples) * 0.28
    current_emis = (monthly_income * emi_ratio).round(-2)

    # 2. Item & Utility Profile Generation
    categories = np.random.choice(CATEGORIES, size=num_samples)

    base_prices = {
        "Electronics": (2000, 120000),
        "Fitness": (1500, 80000),
        "Furniture": (3000, 100000),
        "Fashion": (500, 35000),
        "Appliances": (3000, 90000),
        "Vehicles": (25000, 200000),
        "Hobbies": (1000, 50000),
    }

    item_prices = []
    resale_pcts = []
    maintenances = []
    lifespans = []
    uses_monthly = []
    importance_scores = []

    for cat in categories:
        p_min, p_max = base_prices[cat]
        price = float(np.exp(np.random.uniform(np.log(p_min), np.log(p_max))))
        price = round(price, -1)
        item_prices.append(price)

        # Lifespan: category appropriate
        if cat in ["Fashion", "Hobbies"]:
            lifespan = int(np.random.randint(3, 24))
        elif cat in ["Electronics", "Fitness"]:
            lifespan = int(np.random.randint(12, 48))
        else:
            lifespan = int(np.random.randint(24, 96))
        lifespans.append(lifespan)

        # Dynamic depreciation curve replaces flat random percentages
        _, dyn_pct = calculate_dynamic_resale_value(cat, price, lifespan)
        resale_pcts.append(round(dyn_pct, 2))

        # Maintenance is 0 - 2.5% of item price per month
        maintenance = round(price * float(np.random.uniform(0.0, 0.025)), 1)
        maintenances.append(maintenance)

        # Uses per month: 1 to 45
        uses = int(np.random.randint(1, 45))
        uses_monthly.append(uses)

        # Importance score: 1 to 10
        importance = int(np.random.randint(1, 11))
        importance_scores.append(importance)

    # Assemble raw DataFrame
    df = pd.DataFrame(
        {
            "monthly_income": monthly_income,
            "fixed_expenses": fixed_expenses,
            "current_emis": current_emis,
            "item_price": item_prices,
            "monthly_maintenance": maintenances,
            "resale_value_pct": resale_pcts,
            "category": categories,
            "importance_score": importance_scores,
            "uses_per_month": uses_monthly,
            "lifespan_months": lifespans,
        }
    )

    # 3. Label Ground Truth with Macroeconomic Logic & Behavioral Fuzziness
    recommendation_classes = []

    for _, row in df.iterrows():
        inc = row["monthly_income"]
        exp = row["fixed_expenses"]
        emi = row["current_emis"]
        price = row["item_price"]
        maint = row["monthly_maintenance"]
        lifespan = int(row["lifespan_months"])
        resale = row["resale_value_pct"]
        uses = int(row["uses_per_month"])
        imp = int(row["importance_score"])
        cat = row["category"]

        cf = calculate_dti_and_cashflow(inc, exp, emi)
        fcf = cf["free_cash_flow"]
        safe_emi_cap = cf["max_safe_emi_limit"]
        curr_dti = emi / inc

        tenure = min(max(lifespan, 6), 24)
        fin = calculate_financing_cost(price, annual_rate=0.12, tenure_months=tenure)
        proposed_emi = fin["monthly_emi"]
        projected_dti = (emi + proposed_emi) / inc

        # TVM check
        resale_val = price * resale
        tvm_info = calculate_tvm_tco(price, maint, lifespan, resale_val, annual_discount_rate=0.05)

        # Insolvency & Risk Bounds
        is_insolvent = fcf <= (0.05 * inc)
        is_dti_high = curr_dti > 0.20
        is_low_utility_expensive = (price > (1.8 * fcf)) and (imp <= 4)

        if is_insolvent or is_dti_high or is_low_utility_expensive:
            assigned_class = 0
        elif price <= fcf:
            # Cash Reserve Rule: User has enough liquid cash in 1 month surplus
            # If importance is decent, buy outright without financing interest
            if imp >= 5:
                assigned_class = 1
                # Behavioral Fuzziness (7%): User has cash but chooses financing
                # due to 0% promotional APR or liquidity preservation preference
                if (
                    imp >= 7
                    and lifespan >= 12
                    and proposed_emi <= safe_emi_cap
                    and projected_dti <= 0.20
                    and np.random.rand() < 0.07
                ):
                    assigned_class = 3
            else:
                assigned_class = 2  # Impulse risk cooling-off
        elif (
            imp >= 7
            and lifespan >= 12
            and proposed_emi <= safe_emi_cap
            and projected_dti <= 0.20
            and proposed_emi <= (0.45 * fcf)
            and price > fcf
        ):
            # Class 3: High utility, durable, cannot pay cash outright, but fits safe debt ceiling
            assigned_class = 3
        else:
            # Class 2: Discretionary / save up
            assigned_class = 2

        # 3% general behavioral noise
        if np.random.rand() < 0.03:
            assigned_class = int(np.random.choice([0, 1, 2, 3]))

        recommendation_classes.append(assigned_class)

    df["recommendation_class"] = recommendation_classes

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"[+] Successfully synthesized {len(df)} records to {output_path}")

    return df


if __name__ == "__main__":
    df = generate_synthetic_data(num_samples=5000)
    print("\n--- Recommendation Class Distribution ---")
    class_map = {
        0: "0: Reject",
        1: "1: Buy Outright",
        2: "2: Save Up / Cooling-Off",
        3: "3: Finance via Safe EMI",
    }
    dist = df["recommendation_class"].map(class_map).value_counts(normalize=True) * 100
    print(dist.to_string())
