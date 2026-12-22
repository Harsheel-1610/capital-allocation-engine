"""
Intelligent Capital Allocation & Financial Advisory Engine (Consumer Fintech Edition).

Provides deterministic financial, behavioral, and economic formulations for:
- Regional currency-to-discount rate and live stock market index alignment (yfinance)
- Emergency buffer health telemetry (3-6 month survival runway preservation)
- Subscription vs. One-Time Asset 5-year Present Value (PV) discounting
- Outright vs. EMI financing arbitrage analyzer (liquidity opportunity cost)
- Cumulative cost curves over asset lifespan (cumulative cash drain vs compounding investment)
- Dynamic category-specific depreciation curves (exponential, linear, accelerated)
- Time Value of Money (TVM) Present Value TCO discounting
- Marginal Cost-Per-Use (M-CPU) against user-specified next best alternatives
- Strict Cash Reserve Boundary & behavioral cooling-off mechanics
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Regional Currency to Macroeconomic Risk-Free & Equity Market Defaults
CURRENCY_MACRO_DEFAULTS: Dict[str, Dict[str, object]] = {
    "$": {
        "risk_free_rate": 0.050,
        "inflation_rate": 0.030,
        "label": "USD ($)",
        "market_symbol": "^GSPC",
        "market_name": "S&P 500",
        "default_equity_return": 0.095,
    },
    "€": {
        "risk_free_rate": 0.030,
        "inflation_rate": 0.025,
        "label": "EUR (€)",
        "market_symbol": "^STOXX50E",
        "market_name": "Euro Stoxx 50",
        "default_equity_return": 0.075,
    },
    "£": {
        "risk_free_rate": 0.040,
        "inflation_rate": 0.030,
        "label": "GBP (£)",
        "market_symbol": "^FTSE",
        "market_name": "FTSE 100",
        "default_equity_return": 0.070,
    },
    "₹": {
        "risk_free_rate": 0.070,
        "inflation_rate": 0.055,
        "label": "INR (₹)",
        "market_symbol": "^NSEI",
        "market_name": "Nifty 50",
        "default_equity_return": 0.120,
    },
}

OPPORTUNITY_COST_BENCHMARKS: Dict[str, float] = {
    "Conservative (Fixed Deposit / Risk-Free)": 0.05,
    "Aggressive (Live Equity Market Index)": 0.09,
}


@dataclass(frozen=True)
class FinancialProfile:
    monthly_income: float
    fixed_expenses: float
    current_emis: float
    emergency_fund: float = 0.0  # Liquid savings available for emergencies


@dataclass(frozen=True)
class ItemSpec:
    item_price: float
    monthly_maintenance: float
    category: str
    importance_score: int       # 1 to 10 scale
    uses_per_month: int
    lifespan_months: int
    resale_value_pct: Optional[float] = None
    baseline_alternative_price: Optional[float] = None
    baseline_lifespan_months: Optional[int] = None
    loan_term_months: int = 12
    loan_apr: float = 0.12     # 12% APR default
    discount_rate: float = 0.05 # 5% default (dynamically set by currency)
    is_subscription: bool = False
    subscription_monthly_fee: float = 0.0


def fetch_live_market_return(symbol: str = "^GSPC", fallback_rate: float = 0.095) -> Dict[str, object]:
    """
    Fetches real-world historical compound annual growth rate (CAGR) for major market indices
    using yfinance over a 5-year trailing window. Includes robust fallback on network failure.
    """
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5y")
        if hist is not None and len(hist) > 200:
            p_start = float(hist["Close"].iloc[0])
            p_end = float(hist["Close"].iloc[-1])
            days = (hist.index[-1] - hist.index[0]).days
            years = max(1.0, days / 365.25)
            cagr = (p_end / p_start) ** (1.0 / years) - 1.0
            # Sanity bound: between 2% and 25%
            bounded_cagr = max(0.02, min(0.25, cagr))
            return {
                "symbol": symbol,
                "annualized_return": round(bounded_cagr, 4),
                "is_live": True,
                "years_analyzed": round(years, 1),
                "current_price": round(p_end, 2),
                "source": f"Live Yahoo Finance ({symbol} 5-Yr CAGR: {bounded_cagr * 100:.1f}%)",
            }
    except Exception:
        pass

    return {
        "symbol": symbol,
        "annualized_return": round(fallback_rate, 4),
        "is_live": False,
        "years_analyzed": 5.0,
        "current_price": None,
        "source": f"Historical Benchmark Fallback ({fallback_rate * 100:.1f}%)",
    }


def calculate_emergency_buffer_status(
    profile: FinancialProfile,
    item_price: float = 0.0,
) -> Dict[str, object]:
    """
    Evaluates liquidity runway against the standard personal finance 3-to-6 month rule:
    - Minimum buffer = 3 months of fixed expenses.
    - Optimal buffer = 6 months of fixed expenses.
    """
    monthly_fixed = max(0.01, float(profile.fixed_expenses))
    current_fund = max(0.0, float(profile.emergency_fund))
    price = max(0.0, float(item_price))

    min_safe_buffer = monthly_fixed * 3.0
    optimal_buffer = monthly_fixed * 6.0
    current_runway_months = current_fund / monthly_fixed

    post_purchase_fund = max(0.0, current_fund - price)
    post_purchase_runway_months = post_purchase_fund / monthly_fixed

    is_severely_underfunded = current_fund < min_safe_buffer
    is_compromised_by_purchase = (current_fund >= min_safe_buffer) and (post_purchase_fund < min_safe_buffer)

    if current_fund <= 0:
        health_status = "Critical (No Liquid Reserves)"
        badge_color = "red"
        advice = "You have zero emergency fund. Any discretionary purchase poses immediate insolvency risk."
    elif is_severely_underfunded:
        health_status = "Danger (< 3 Months Runway)"
        badge_color = "red"
        shortfall = min_safe_buffer - current_fund
        advice = f"Your savings cover only {current_runway_months:.1f} months. Build a safety cushion before purchasing."
    elif is_compromised_by_purchase:
        health_status = "Warning (Purchase Breaches Safety Floor)"
        badge_color = "orange"
        advice = f"Paying outright for this item drains your safety runway from {current_runway_months:.1f} to {post_purchase_runway_months:.1f} months."
    elif current_fund < optimal_buffer:
        health_status = "Fair (3-6 Months Runway)"
        badge_color = "blue"
        advice = f"Solid 3-month foundation ({current_runway_months:.1f} months). Safe to allocate discretionary income."
    else:
        health_status = "Excellent (6+ Months Runway)"
        badge_color = "green"
        advice = f"Robust fortress balance sheet ({current_runway_months:.1f} months). Zero liquidity stress."

    return {
        "current_fund": round(current_fund, 2),
        "min_safe_buffer": round(min_safe_buffer, 2),
        "optimal_buffer": round(optimal_buffer, 2),
        "current_runway_months": round(current_runway_months, 1),
        "post_purchase_fund": round(post_purchase_fund, 2),
        "post_purchase_runway_months": round(post_purchase_runway_months, 1),
        "is_severely_underfunded": is_severely_underfunded,
        "is_compromised_by_purchase": is_compromised_by_purchase,
        "health_status": health_status,
        "badge_color": badge_color,
        "advice": advice,
    }


def calculate_subscription_pv_5yr(
    monthly_cost: float,
    annual_discount_rate: float = 0.05,
    tenure_months: int = 60,
) -> Dict[str, float]:
    """
    Computes the true multi-year commitment of recurring subscriptions.
    A $30/month software or fitness subscription is NOT $30; it is a $1,800 nominal
    cash commitment over 5 years.
    """
    m = max(0.0, float(monthly_cost))
    r = max(0.001, float(annual_discount_rate)) / 12.0
    n = max(1, int(tenure_months))

    nominal_total = m * n
    # Annuity Present Value: PV = M * [ (1 - (1+r)^-n) / r ]
    pv_factor = (1.0 - ((1.0 + r) ** (-n))) / r
    present_value = m * pv_factor

    # Compound Future Value if this monthly amount was invested instead:
    # FV = M * [ ((1+r)^n - 1) / r ]
    invest_r = 0.09 / 12.0  # Assumed 9% equity growth for opportunity comparison
    invest_fv_5yr = m * (((1.0 + invest_r) ** n - 1.0) / invest_r)
    invest_fv_10yr = m * (((1.0 + invest_r) ** 120 - 1.0) / invest_r)

    return {
        "monthly_fee": round(m, 2),
        "nominal_5yr_cost": round(nominal_total, 2),
        "pv_5yr_commitment": round(present_value, 2),
        "invested_opportunity_5yr": round(invest_fv_5yr, 2),
        "invested_opportunity_10yr": round(invest_fv_10yr, 2),
        "wealth_lost_5yr": round(max(0.0, invest_fv_5yr - nominal_total), 2),
    }


def compare_outright_vs_emi(
    principal: float,
    apr: float,
    tenure_months: int,
    investment_rate: float,
) -> Dict[str, object]:
    """
    Rigorous Outright vs. EMI Liquidity Arbitrage Analyzer.
    Evaluates:
    - Path A (Outright): Pay upfront principal P today.
    - Path B (EMI): Pay monthly installment E over N months, keeping principal P invested.
    """
    p = max(0.0, float(principal))
    apr_val = max(0.0, float(apr))
    n = max(1, int(tenure_months))
    r_inv = max(0.0, float(investment_rate))

    financing = calculate_financing_cost(p, apr_val, n)
    monthly_emi = financing["monthly_emi"]
    total_repayment = financing["total_repayment"]
    total_interest = financing["total_interest_paid"]

    # Investment compounding:
    # If user takes EMI, they keep P invested in an asset earning r_inv annually.
    monthly_inv_r = r_inv / 12.0
    compounded_principal_fv = p * ((1.0 + monthly_inv_r) ** n)
    investment_gains = max(0.0, compounded_principal_fv - p)

    # Net wealth impact comparison:
    # Under EMI: Cost is total_repayment, but gain on retained liquidity is investment_gains.
    # Net EMI Cost = total_repayment - investment_gains
    net_emi_effective_cost = total_repayment - investment_gains
    arbitrage_savings = round(p - net_emi_effective_cost, 2)

    is_emi_financially_superior = (arbitrage_savings > 0) and (r_inv > apr_val)

    if apr_val <= 0.0:
        verdict = "Zero-Cost EMI Arbitrage (Superior to Outright)"
        summary = "Since financing is 0% APR, keeping your cash invested while paying via EMI is mathematically optimal."
    elif is_emi_financially_superior:
        verdict = "EMI Arbitrage Favored (Investment Yield Outpaces Loan APR)"
        summary = (
            f"Your projected investment return ({r_inv * 100:.1f}%) exceeds the loan APR ({apr_val * 100:.1f}%). "
            f"Keeping your cash invested yields a net arbitrage gain of {arbitrage_savings:.2f}."
        )
    else:
        verdict = "Buy Outright Favored (Avoid Costly Financing Interest)"
        summary = (
            f"Financing at {apr_val * 100:.1f}% APR costs {total_interest:.2f} in interest, "
            f"surpassing realistic investment gains. Pay cash upfront to eliminate unnecessary borrowing drag."
        )

    return {
        "principal": round(p, 2),
        "tenure_months": n,
        "loan_apr_pct": round(apr_val * 100.0, 2),
        "monthly_emi": round(monthly_emi, 2),
        "total_emi_paid": round(total_repayment, 2),
        "total_interest_paid": round(total_interest, 2),
        "compounded_investment_fv": round(compounded_principal_fv, 2),
        "investment_gains": round(investment_gains, 2),
        "net_emi_effective_cost": round(net_emi_effective_cost, 2),
        "arbitrage_savings": arbitrage_savings,
        "is_emi_financially_superior": is_emi_financially_superior,
        "verdict": verdict,
        "summary": summary,
    }


def generate_cumulative_cost_curve(
    item_price: float,
    monthly_maintenance: float,
    lifespan_months: int,
    is_subscription: bool = False,
    monthly_emi: float = 0.0,
    loan_months: int = 0,
    annual_investment_rate: float = 0.08,
) -> Dict[str, object]:
    """
    Generates monthly cumulative cash-outflow vectors over the item's lifespan,
    contrasting actual money spent vs. what that money would have compounded to if invested.
    """
    n = max(1, int(lifespan_months))
    p = max(0.0, float(item_price))
    m = max(0.0, float(monthly_maintenance))
    emi = max(0.0, float(monthly_emi))
    loan_n = min(n, max(0, int(loan_months)))
    r_inv = max(0.0, float(annual_investment_rate)) / 12.0

    months = list(range(n + 1))
    cumulative_outright: List[float] = []
    cumulative_financed: List[float] = []
    cumulative_subscription: List[float] = []
    invested_opportunity: List[float] = []

    running_outright = p
    running_financed = 0.0
    running_sub = 0.0
    running_invested = p

    for month in months:
        if month == 0:
            cumulative_outright.append(round(p, 2))
            cumulative_financed.append(0.0)
            cumulative_subscription.append(0.0)
            invested_opportunity.append(round(p, 2))
        else:
            # Outright spending
            running_outright += m
            cumulative_outright.append(round(running_outright, 2))

            # Financed spending
            monthly_financed_outflow = m + (emi if month <= loan_n else 0.0)
            running_financed += monthly_financed_outflow
            cumulative_financed.append(round(running_financed, 2))

            # Subscription spending
            running_sub += m
            cumulative_subscription.append(round(running_sub, 2))

            # Opportunity cost compounding
            running_invested = (running_invested * (1.0 + r_inv)) + (m * 0.5)
            invested_opportunity.append(round(running_invested, 2))

    return {
        "months": months,
        "cumulative_outright": cumulative_outright,
        "cumulative_financed": cumulative_financed,
        "cumulative_subscription": cumulative_subscription,
        "invested_opportunity": invested_opportunity,
        "final_outright_spend": cumulative_outright[-1],
        "final_financed_spend": cumulative_financed[-1],
        "final_subscription_spend": cumulative_subscription[-1],
        "final_invested_wealth_lost": round(invested_opportunity[-1] - cumulative_outright[-1], 2),
    }


def calculate_dynamic_resale_value(
    category: str,
    item_price: float,
    lifespan_months: int,
) -> Tuple[float, float]:
    """
    Applies empirical, category-specific depreciation functions:
    - Electronics / Tech: Rapid exponential decay (e^-0.032*t)
    - Vehicles: Accelerated double-declining decay (day 1 drop + 18% annual)
    - Furniture & Appliances: Modified linear decay down to salvage floor
    - Fashion & Hobbies: Immediate steep salvage decline
    """
    p = max(0.0, float(item_price))
    t = max(1, int(lifespan_months))
    cat = category.strip().title()

    if cat == "Electronics":
        decay_factor = max(0.08, math.exp(-0.032 * t))
    elif cat == "Vehicles":
        decay_factor = max(0.15, 0.85 * ((1.0 - (0.18 / 12.0)) ** t))
    elif cat in ["Furniture", "Appliances"]:
        decay_factor = max(0.12, 1.0 - (0.75 * min(1.0, t / 72.0)))
    elif cat in ["Fashion", "Hobbies"]:
        decay_factor = max(0.05, 0.45 * math.exp(-0.055 * t))
    else:
        decay_factor = max(0.10, math.exp(-0.025 * t))

    resale_value = round(p * decay_factor, 2)
    resale_pct = round(decay_factor, 4)
    return resale_value, resale_pct


def calculate_financing_cost(
    principal: float,
    annual_rate: float,
    tenure_months: int,
) -> Dict[str, float]:
    """
    Standard amortized loan installment and total cost of financing.
    Formula: E = P * r * (1+r)^n / ((1+r)^n - 1)
    """
    p = max(0.0, float(principal))
    n = max(1, int(tenure_months))
    apr = max(0.0, float(annual_rate))

    if p <= 0.0:
        return {"monthly_emi": 0.0, "total_repayment": 0.0, "total_interest_paid": 0.0}

    if apr <= 0.0:
        monthly_emi = round(p / n, 2)
        return {"monthly_emi": monthly_emi, "total_repayment": p, "total_interest_paid": 0.0}

    r = apr / 12.0
    factor = (1.0 + r) ** n
    emi = p * r * factor / (factor - 1.0)
    total_repayment = emi * n
    total_interest = max(0.0, total_repayment - p)

    return {
        "monthly_emi": round(float(emi), 2),
        "total_repayment": round(float(total_repayment), 2),
        "total_interest_paid": round(float(total_interest), 2),
    }


def calculate_tvm_tco(
    item_price: float,
    monthly_maintenance: float,
    lifespan_months: int,
    resale_value: float,
    annual_discount_rate: float = 0.05,
    financing_interest: float = 0.0,
) -> Dict[str, float]:
    """
    Calculates both Nominal TCO and Time Value of Money (TVM) Present Value TCO.
    Discounts future maintenance annuities and salvage recoupment back to PV:
    PV(Maintenance) = M * [(1 - (1+i)^-n) / i]
    PV(Resale) = Resale / (1+i)^n
    TCO_PV = Price + PV(Maintenance) - PV(Resale) + Financing Interest
    """
    p = max(0.0, float(item_price))
    m = max(0.0, float(monthly_maintenance))
    n = max(1, int(lifespan_months))
    resale = max(0.0, float(resale_value))
    rate = max(0.001, float(annual_discount_rate))
    i = rate / 12.0

    nominal_maintenance = m * n
    nominal_tco = p + nominal_maintenance - resale + financing_interest

    pv_maint_factor = (1.0 - ((1.0 + i) ** (-n))) / i
    pv_maintenance = m * pv_maint_factor
    pv_resale = resale / ((1.0 + i) ** n)
    tvm_tco = p + pv_maintenance - pv_resale + financing_interest

    return {
        "nominal_tco": round(float(nominal_tco), 2),
        "tvm_tco": round(float(tvm_tco), 2),
        "pv_maintenance": round(float(pv_maintenance), 2),
        "pv_resale": round(float(pv_resale), 2),
        "discount_rate_used": round(rate, 4),
        "total_interest_paid": round(float(financing_interest), 2),
    }


def calculate_cpu(tco: float, uses_per_month: int, lifespan_months: int) -> float:
    """Cost-Per-Use (CPU) = TCO / Total Lifetime Uses."""
    total_lifetime_uses = max(1, int(uses_per_month) * int(lifespan_months))
    return round(max(0.0, float(tco)) / total_lifetime_uses, 2)


def calculate_marginal_cpu(
    premium_tco: float,
    premium_lifespan_months: int,
    premium_uses_per_month: int,
    baseline_price: float,
    baseline_lifespan_months: int,
    category: str,
    annual_discount_rate: float,
) -> Dict[str, float]:
    """
    Computes Marginal Cost-Per-Use (M-CPU) over a standard baseline alternative,
    accounting for differences in lifespans between the premium item and cheaper alternative.
    """
    base_p = max(0.0, float(baseline_price))
    base_life = max(1, int(baseline_lifespan_months))
    prem_life = max(1, int(premium_lifespan_months))
    uses_monthly = max(1, int(premium_uses_per_month))

    base_resale, _ = calculate_dynamic_resale_value(category, base_p, base_life)
    base_tvm = calculate_tvm_tco(
        item_price=base_p,
        monthly_maintenance=0.0,
        lifespan_months=base_life,
        resale_value=base_resale,
        annual_discount_rate=annual_discount_rate,
    )
    base_tco = base_tvm["tvm_tco"]

    total_premium_uses = max(1, uses_monthly * prem_life)
    total_baseline_uses = max(1, uses_monthly * base_life)

    cpu_premium = float(premium_tco) / total_premium_uses
    cpu_baseline = base_tco / total_baseline_uses

    marginal_cpu = max(0.0, cpu_premium - cpu_baseline)
    markup_pct = ((cpu_premium - cpu_baseline) / max(0.001, cpu_baseline)) * 100.0

    return {
        "baseline_tco": round(base_tco, 2),
        "baseline_lifespan_months": base_life,
        "premium_lifespan_months": prem_life,
        "cpu_premium": round(cpu_premium, 2),
        "cpu_baseline": round(cpu_baseline, 2),
        "delta_tco": round(max(0.0, float(premium_tco) - base_tco), 2),
        "marginal_cpu": round(marginal_cpu, 2),
        "premium_cpu_markup_pct": round(markup_pct, 1),
    }


def calculate_dti_and_cashflow(
    monthly_income: float,
    fixed_expenses: float,
    current_emis: float,
    dti_cap: float = 0.20,
) -> Dict[str, float]:
    """Computes Debt-to-Income (DTI), Free Cash Flow, and Safe EMI headroom."""
    income = max(0.01, float(monthly_income))
    current_dti = float(current_emis) / income
    free_cash_flow = income - float(fixed_expenses) - float(current_emis)
    max_total_emi_allowed = income * dti_cap
    safe_emi_headroom = max(0.0, max_total_emi_allowed - float(current_emis))

    return {
        "monthly_income": round(income, 2),
        "fixed_expenses": round(float(fixed_expenses), 2),
        "current_emis": round(float(current_emis), 2),
        "current_dti_pct": round(current_dti * 100.0, 2),
        "free_cash_flow": round(free_cash_flow, 2),
        "max_safe_emi_limit": round(safe_emi_headroom, 2),
        "dti_breached": bool(current_dti > dti_cap),
    }


def calculate_post_purchase_fcf(
    original_fcf: float,
    monthly_maintenance: float,
    proposed_emi: float,
    recommendation_class: int,
) -> Dict[str, float]:
    """
    Computes remaining discretionary free cash flow post-purchase:
    Remaining FCF = Starting Free Cash Flow - Monthly Maintenance - (EMI if Recommendation Class is 3)
    """
    effective_emi = float(proposed_emi) if int(recommendation_class) == 3 else 0.0
    maintenance = max(0.0, float(monthly_maintenance))
    remaining_fcf = float(original_fcf) - maintenance - effective_emi
    depletion_pct = (
        ((float(original_fcf) - remaining_fcf) / max(0.01, float(original_fcf))) * 100.0
        if original_fcf > 0
        else 100.0
    )
    maintenance_drain_pct = (
        (maintenance / max(0.01, float(original_fcf))) * 100.0
        if original_fcf > 0
        else 100.0
    )

    return {
        "starting_fcf": round(float(original_fcf), 2),
        "original_fcf": round(float(original_fcf), 2),
        "monthly_maintenance": round(maintenance, 2),
        "effective_emi": round(effective_emi, 2),
        "remaining_fcf": round(remaining_fcf, 2),
        "maintenance_drain_pct": round(maintenance_drain_pct, 1),
        "fcf_depletion_pct": round(min(100.0, max(0.0, depletion_pct)), 1),
    }


def simulate_opportunity_cost(
    principal: float,
    annual_rate: float = 0.08,
    years: int = 10,
) -> Tuple[float, List[float], List[int]]:
    """Simulates compounding growth of the principal over 10 years."""
    clean_p = max(0.0, float(principal))
    years_axis = list(range(years + 1))
    trajectory = [round(clean_p * ((1.0 + annual_rate) ** yr), 2) for yr in years_axis]
    final_future_value = trajectory[-1]
    return final_future_value, trajectory, years_axis


def simulate_lifespan_opportunity_cost(
    principal: float,
    annual_rate: float,
    lifespan_months: int,
) -> Dict[str, float]:
    """Calculates compounding index growth of the principal over the item's specific lifespan."""
    clean_p = max(0.0, float(principal))
    n = max(1, int(lifespan_months))
    r = max(0.0, float(annual_rate))
    monthly_r = r / 12.0
    future_value = clean_p * ((1.0 + monthly_r) ** n)
    gain = future_value - clean_p
    return {
        "lifespan_future_value": round(float(future_value), 2),
        "lifespan_opportunity_cost": round(float(gain), 2),
        "lifespan_months": n,
        "annual_rate": round(r, 4),
    }


def evaluate_financial_recommendation(
    profile: FinancialProfile,
    item: ItemSpec,
    recommendation_class: Optional[int] = None,
) -> Dict[str, object]:
    """
    Comprehensive financial evaluation integrating TVM TCO, dynamic depreciation,
    financing costs, emergency buffer constraints, and subscription analytics.
    """
    # 1. Dynamic Depreciation & Resale
    if item.resale_value_pct is not None and item.resale_value_pct > 0:
        resale_value = round(item.item_price * item.resale_value_pct, 2)
        resale_pct = item.resale_value_pct
    else:
        resale_value, resale_pct = calculate_dynamic_resale_value(
            category=item.category,
            item_price=item.item_price,
            lifespan_months=item.lifespan_months,
        )

    # 2. Financing Calculations
    financing_info = calculate_financing_cost(
        principal=item.item_price,
        annual_rate=item.loan_apr,
        tenure_months=item.loan_term_months,
    )
    estimated_emi = financing_info["monthly_emi"]
    total_interest = financing_info["total_interest_paid"]

    # 3. TVM & Nominal TCO
    tvm_data = calculate_tvm_tco(
        item_price=item.item_price,
        monthly_maintenance=item.monthly_maintenance,
        lifespan_months=item.lifespan_months,
        resale_value=resale_value,
        annual_discount_rate=item.discount_rate,
        financing_interest=total_interest if recommendation_class == 3 else 0.0,
    )
    tco_pv = tvm_data["tvm_tco"]
    tco_nominal = tvm_data["nominal_tco"]
    cpu_pv = calculate_cpu(tco_pv, item.uses_per_month, item.lifespan_months)
    cpu_nominal = calculate_cpu(tco_nominal, item.uses_per_month, item.lifespan_months)

    # 4. Cash Flow & Debt Telemetry
    cashflow_metrics = calculate_dti_and_cashflow(
        monthly_income=profile.monthly_income,
        fixed_expenses=profile.fixed_expenses,
        current_emis=profile.current_emis,
    )
    free_cash = cashflow_metrics["free_cash_flow"]
    safe_emi_cap = cashflow_metrics["max_safe_emi_limit"]
    is_dti_breached = cashflow_metrics["dti_breached"]
    projected_dti = (profile.current_emis + estimated_emi) / max(1.0, profile.monthly_income)

    # 5. Emergency Buffer Telemetry
    buffer_status = calculate_emergency_buffer_status(profile, item.item_price)

    # 6. Opportunity Cost: 10-Year View & Lifespan View
    future_val_10yr, trajectory_10yr, years_axis_10yr = simulate_opportunity_cost(
        principal=item.item_price,
        annual_rate=item.discount_rate,
        years=10,
    )
    lost_wealth_10yr = round(future_val_10yr - item.item_price, 2)
    lifespan_opp = simulate_lifespan_opportunity_cost(
        principal=item.item_price,
        annual_rate=item.discount_rate,
        lifespan_months=item.lifespan_months,
    )

    # 7. Marginal Utility Comparison
    baseline_price = (
        item.baseline_alternative_price
        if item.baseline_alternative_price is not None and item.baseline_alternative_price > 0
        else round(item.item_price * 0.55, 2)
    )
    baseline_lifespan = (
        item.baseline_lifespan_months
        if item.baseline_lifespan_months is not None and item.baseline_lifespan_months > 0
        else max(1, item.lifespan_months // 2)
    )
    marginal_metrics = calculate_marginal_cpu(
        premium_tco=tco_pv,
        premium_lifespan_months=item.lifespan_months,
        premium_uses_per_month=item.uses_per_month,
        baseline_price=baseline_price,
        baseline_lifespan_months=baseline_lifespan,
        category=item.category,
        annual_discount_rate=item.discount_rate,
    )

    # 8. Subscription Analytics (if applicable)
    subscription_metrics = (
        calculate_subscription_pv_5yr(
            monthly_cost=item.subscription_monthly_fee if item.subscription_monthly_fee > 0 else item.monthly_maintenance,
            annual_discount_rate=item.discount_rate,
        )
        if item.is_subscription
        else None
    )

    # 9. Outright vs EMI Comparison
    outright_vs_emi = compare_outright_vs_emi(
        principal=item.item_price,
        apr=item.loan_apr,
        tenure_months=item.loan_term_months,
        investment_rate=item.discount_rate,
    )

    # 10. Cumulative Cost Curves
    cumulative_curves = generate_cumulative_cost_curve(
        item_price=item.item_price,
        monthly_maintenance=item.monthly_maintenance,
        lifespan_months=item.lifespan_months,
        is_subscription=item.is_subscription,
        monthly_emi=estimated_emi,
        loan_months=item.loan_term_months,
        annual_investment_rate=item.discount_rate,
    )

    # -------------------------------------------------------------------------
    # 11. Strict Cash Reserve Boundary & Emergency Buffer Heuristics
    # -------------------------------------------------------------------------
    can_pay_cash_immediately = (item.item_price <= free_cash) and (free_cash > 0)
    has_underfunded_buffer = bool(buffer_status["is_severely_underfunded"])

    if is_dti_breached or free_cash <= 0 or (item.item_price > (2.5 * free_cash) and item.importance_score <= 4):
        heuristic_class = 0  # Reject
        rationale = "Debt capacity breached or severely negative utility-to-cashflow ratio."
    elif can_pay_cash_immediately:
        # Check emergency buffer protection rule
        if has_underfunded_buffer and profile.emergency_fund > 0:
            heuristic_class = 2  # Demote to Save Up / Cooling-Off to preserve liquidity
            rationale = "Emergency buffer compromised: You have less than 3 months of emergency runway. Preserve liquid cash before paying outright."
        elif item.importance_score >= 5:
            heuristic_class = 1  # Buy Outright
            rationale = "Cash reserve rule: Purchase is fully payable from 1-month surplus with adequate safety runway."
        else:
            heuristic_class = 2  # Save Up / Cooling-Off
            rationale = "Affordable via cash, but low necessity indicates an impulse buy. 72-hour cooling-off lock recommended."
    elif (
        item.importance_score >= 7
        and item.lifespan_months >= 12
        and estimated_emi <= safe_emi_cap
        and projected_dti <= 0.20
        and estimated_emi <= (0.45 * free_cash)
    ):
        heuristic_class = 3  # Finance via Safe EMI
        rationale = "High-importance durable asset exceeding single-month surplus, safely serviceable within 20% DTI."
    else:
        heuristic_class = 2  # Save Up / Cooling-Off
        rationale = "Discretionary item with impulse spend risk. Impose 72-hour cognitive friction lock."

    # Active class for post-purchase cash flow computation
    active_class = recommendation_class if recommendation_class is not None else heuristic_class
    post_purchase_cf = calculate_post_purchase_fcf(
        original_fcf=free_cash,
        monthly_maintenance=item.monthly_maintenance,
        proposed_emi=estimated_emi,
        recommendation_class=active_class,
    )

    return {
        "tco": tco_pv,
        "tco_nominal": tco_nominal,
        "tvm_details": tvm_data,
        "cpu": cpu_pv,
        "cpu_nominal": cpu_nominal,
        "resale_value": resale_value,
        "resale_pct": resale_pct,
        "cashflow": cashflow_metrics,
        "emergency_buffer": buffer_status,
        "financing_details": financing_info,
        "estimated_emi": estimated_emi,
        "total_interest_paid": total_interest,
        "ten_year_opportunity_cost": future_val_10yr,
        "lost_wealth": lost_wealth_10yr,
        "growth_trajectory": trajectory_10yr,
        "years_axis": years_axis_10yr,
        "lifespan_opportunity_cost": lifespan_opp,
        "marginal_utility": marginal_metrics,
        "subscription_metrics": subscription_metrics,
        "outright_vs_emi": outright_vs_emi,
        "cumulative_curves": cumulative_curves,
        "baseline_price": baseline_price,
        "baseline_lifespan_months": baseline_lifespan,
        "heuristic_class": heuristic_class,
        "heuristic_rationale": rationale,
        "post_purchase_fcf": post_purchase_cf,
        "post_purchase_cashflow": post_purchase_cf,
        "can_pay_cash_immediately": can_pay_cash_immediately,
    }
