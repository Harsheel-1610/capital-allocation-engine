"""
Streamlit Application: Intelligent Capital Allocation & Purchase Recommendation Engine.
(Consumer Fintech & 3-Tier Behavioral Economics Edition)

Features:
- Programmatic 4-Step Decision Wizard (Baseline -> Purchase Details -> AI Verdict -> 3-Tier Vault)
- Emergency Fund Buffer Health Telemetry (3 to 6-month survival runway protection)
- Live Macroeconomic Equity Benchmark via Yahoo Finance (yfinance trailing 5-year CAGR)
- [One-Time Asset] vs. [Recurring Subscription] 5-Year Present Value analyzer
- Outright vs. EMI Liquidity Arbitrage comparison (evaluating opportunity cost of cash)
- Compounding Cumulative Cost Area Chart & Future Cash Flow Waterfall Chart
- De-jargonized consumer UI with expandable "Geek Out: See the AI Math" section (SHAP)
- 3-Tier Behavioral Vault: Active Quarantine, The Graveyard (Wealth Saved), Approved Capital
"""

import os
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from advisor import (
    CURRENCY_MACRO_DEFAULTS,
    FinancialProfile,
    ItemSpec,
    calculate_dynamic_resale_value,
    calculate_emergency_buffer_status,
    calculate_subscription_pv_5yr,
    compare_outright_vs_emi,
    evaluate_financial_recommendation,
    fetch_live_market_return,
    generate_cumulative_cost_curve,
)
from database import (
    init_db,
    add_item_to_cooling_off,
    get_active_vault_items,
    get_graveyard_items,
    get_approved_capital_items,
    get_3tier_vault_metrics,
    update_item_status,
)
from model_trainer import (
    CLASS_LABELS,
    generate_shap_explanation,
)
from scraper import scrape_product_price

# ---------------------------------------------------------
# Page Configuration & Clean Fintech Styles
# ---------------------------------------------------------
st.set_page_config(
    page_title="Capital Allocation & Purchase Engine",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Metric Card Modernization */
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1E293B;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.90rem;
        font-weight: 600;
        color: #64748B;
    }
    .status-badge-locked {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 5px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .status-badge-unlocked {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 5px 12px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .badge-graveyard {
        background-color: #F1F5F9;
        color: #475569;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .fintech-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    /* Horizontal Radio Wizard Bar */
    div[data-testid="stRadio"] > div {
        background-color: #F8FAFC;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_db()
MODEL_PATH = "models/recommender_rf.joblib"


@st.cache_resource
def load_ml_bundle(path: str):
    if not os.path.exists(path):
        from model_trainer import train_and_evaluate
        _, bundle = train_and_evaluate(model_save_path=path)
        return bundle
    return joblib.load(path)


ml_bundle = load_ml_bundle(MODEL_PATH)


@st.cache_data(ttl=3600)
def get_cached_market_cagr(symbol: str, fallback_rate: float):
    return fetch_live_market_return(symbol=symbol, fallback_rate=fallback_rate)


# ---------------------------------------------------------
# Sidebar: Regional Currency & Live Macro Settings
# ---------------------------------------------------------
st.sidebar.title("⚙️ Regional Settings")

currency_choice = st.sidebar.selectbox(
    "Global Currency",
    options=["$ (USD)", "€ (EUR)", "£ (GBP)", "₹ (INR)"],
    index=0,
    help="Ties currency symbol and regional macroeconomic risk-free and equity benchmarks.",
)

CURRENCY_MAP = {
    "$ (USD)": "$",
    "€ (EUR)": "€",
    "£ (GBP)": "£",
    "₹ (INR)": "₹",
}
curr_sym = CURRENCY_MAP[currency_choice]
regional_macro = CURRENCY_MACRO_DEFAULTS[curr_sym]

st.sidebar.markdown(f"**Region:** {regional_macro['label']}")
st.sidebar.caption(
    f"• **Risk-Free Rate:** {regional_macro['risk_free_rate']*100:.1f}%\n"
    f"• **Inflation Target:** {regional_macro['inflation_rate']*100:.1f}%\n"
    f"• **Benchmark Index:** {regional_macro['market_name']} (`{regional_macro['market_symbol']}`)"
)

# ---------------------------------------------------------
# Wizard Step & State Management
# ---------------------------------------------------------
WIZARD_STEPS = [
    "📋 Step 1: Financial Baseline",
    "📦 Step 2: Purchase Details",
    "🎯 Step 3: AI Verdict & Analysis",
    "🔒 Step 4: 72-Hour Vault",
]

if "current_step" not in st.session_state:
    st.session_state.current_step = WIZARD_STEPS[0]

# Session State Defaults
if "monthly_income" not in st.session_state:
    st.session_state.monthly_income = 75000.0
if "fixed_expenses" not in st.session_state:
    st.session_state.fixed_expenses = 32000.0
if "current_emis" not in st.session_state:
    st.session_state.current_emis = 4500.0
if "emergency_fund" not in st.session_state:
    st.session_state.emergency_fund = 95000.0  # Approx ~3 months runway default

if "is_subscription" not in st.session_state:
    st.session_state.is_subscription = False
if "item_name" not in st.session_state:
    st.session_state.item_name = "Sony WH-1000XM5 Wireless Noise-Cancelling Headphones"
if "item_price" not in st.session_state:
    st.session_state.item_price = 26990.0
if "baseline_price" not in st.session_state:
    st.session_state.baseline_price = 12000.0
if "baseline_lifespan" not in st.session_state:
    st.session_state.baseline_lifespan = 18
if "category" not in st.session_state:
    st.session_state.category = "Electronics"
if "monthly_maint" not in st.session_state:
    st.session_state.monthly_maint = 100.0
if "importance_score" not in st.session_state:
    st.session_state.importance_score = 7
if "uses_per_month" not in st.session_state:
    st.session_state.uses_per_month = 24
if "usage_unit" not in st.session_state:
    st.session_state.usage_unit = "Times/Month"
if "lifespan_months" not in st.session_state:
    st.session_state.lifespan_months = 36
if "loan_term" not in st.session_state:
    st.session_state.loan_term = 12
if "loan_apr" not in st.session_state:
    st.session_state.loan_apr = 12.0
if "benchmark_type" not in st.session_state:
    st.session_state.benchmark_type = "Conservative (Fixed Deposit / Risk-Free)"
if "scraper_locked" not in st.session_state:
    st.session_state.scraper_locked = False
if "manual_override" not in st.session_state:
    st.session_state.manual_override = False


def load_scenario_a():
    """Scenario A: Low Utility / Impulse Buy (Luxury Titanium Smartwatch)"""
    st.session_state.monthly_income = 65000.0
    st.session_state.fixed_expenses = 36000.0
    st.session_state.current_emis = 11000.0
    st.session_state.emergency_fund = 40000.0  # Underfunded: only ~1.1 months buffer
    st.session_state.is_subscription = False
    st.session_state.item_name = "Luxury Titanium Smartwatch Series 9"
    st.session_state.item_price = 48000.0
    st.session_state.baseline_price = 14000.0
    st.session_state.baseline_lifespan = 12
    st.session_state.category = "Electronics"
    st.session_state.monthly_maint = 300.0
    st.session_state.importance_score = 3
    st.session_state.uses_per_month = 5
    st.session_state.usage_unit = "Times/Month"
    st.session_state.lifespan_months = 18
    st.session_state.loan_term = 12
    st.session_state.loan_apr = 14.5
    st.session_state.scraper_locked = False
    st.session_state.manual_override = False


def load_scenario_b():
    """Scenario B: High Utility / Productive Asset (Ergonomic Workstation Setup)"""
    st.session_state.monthly_income = 85000.0
    st.session_state.fixed_expenses = 30000.0
    st.session_state.current_emis = 3000.0
    st.session_state.emergency_fund = 180000.0  # Fortress: 6 months buffer
    st.session_state.is_subscription = False
    st.session_state.item_name = "Ergonomic Motorized Desk & Spinal Mesh Chair"
    st.session_state.item_price = 32000.0
    st.session_state.baseline_price = 11000.0
    st.session_state.baseline_lifespan = 24
    st.session_state.category = "Furniture"
    st.session_state.monthly_maint = 50.0
    st.session_state.importance_score = 9
    st.session_state.uses_per_month = 26
    st.session_state.usage_unit = "Times/Month"
    st.session_state.lifespan_months = 60
    st.session_state.loan_term = 24
    st.session_state.loan_apr = 10.0
    st.session_state.scraper_locked = False
    st.session_state.manual_override = False


def load_scenario_c():
    """Scenario C: Recurring Software/Fitness Subscription"""
    st.session_state.monthly_income = 70000.0
    st.session_state.fixed_expenses = 28000.0
    st.session_state.current_emis = 2000.0
    st.session_state.emergency_fund = 100000.0
    st.session_state.is_subscription = True
    st.session_state.item_name = "Premium All-Access SaaS & Fitness Membership"
    st.session_state.item_price = 49.0
    st.session_state.baseline_price = 15.0
    st.session_state.baseline_lifespan = 12
    st.session_state.category = "Fitness"
    st.session_state.monthly_maint = 49.0
    st.session_state.importance_score = 5
    st.session_state.uses_per_month = 12
    st.session_state.usage_unit = "Sessions/Month"
    st.session_state.lifespan_months = 60
    st.session_state.loan_term = 12
    st.session_state.loan_apr = 0.0
    st.session_state.scraper_locked = False
    st.session_state.manual_override = False


# ---------------------------------------------------------
# Main Page Header & Programmatic Navigation Bar
# ---------------------------------------------------------
st.title("💎 Intelligent Capital Allocation Engine")
st.caption(
    "A production consumer fintech wizard evaluating purchases through **emergency runway defense**, "
    "**true multi-year cost**, **outright vs. loan arbitrage**, and **72-hour cognitive friction**."
)

# Apply programmatic navigation (e.g. "Proceed" buttons) before the keyed radio
# is instantiated; a keyed widget ignores `index` once it has state.
if "pending_step" in st.session_state:
    st.session_state.current_step = st.session_state.pop("pending_step")
    st.session_state.wizard_nav_bar = st.session_state.current_step
if "wizard_nav_bar" not in st.session_state:
    st.session_state.wizard_nav_bar = st.session_state.current_step

step_selection = st.radio(
    "Workflow Navigation",
    options=WIZARD_STEPS,
    horizontal=True,
    label_visibility="collapsed",
    key="wizard_nav_bar",
)

if step_selection != st.session_state.current_step:
    st.session_state.current_step = step_selection
    st.rerun()

st.write("---")

UNIT_LABELS = {
    "Times/Month": "Use",
    "Hours/Month": "Hour",
    "Sessions/Month": "Session",
}
unit_name = UNIT_LABELS.get(st.session_state.usage_unit, "Use")


# =========================================================
# STEP 1: FINANCIAL BASELINE
# =========================================================
if st.session_state.current_step == WIZARD_STEPS[0]:
    st.markdown("#### ⚡ Quick Load Presets")
    sc_col1, sc_col2, sc_col3, sc_col4 = st.columns([1.2, 1.2, 1.2, 1])

    with sc_col1:
        if st.button("🔴 Scenario A: Impulse Buy", width="stretch"):
            load_scenario_a()
            st.rerun()
    with sc_col2:
        if st.button("🟢 Scenario B: High-Value Asset", width="stretch"):
            load_scenario_b()
            st.rerun()
    with sc_col3:
        if st.button("🔄 Scenario C: Subscription", width="stretch"):
            load_scenario_c()
            st.rerun()
    with sc_col4:
        if st.button("♻️ Reset", width="stretch"):
            st.session_state.monthly_income = 75000.0
            st.session_state.fixed_expenses = 32000.0
            st.session_state.current_emis = 4500.0
            st.session_state.emergency_fund = 95000.0
            st.session_state.is_subscription = False
            st.session_state.item_name = "Sony WH-1000XM5 Wireless Noise-Cancelling Headphones"
            st.session_state.item_price = 26990.0
            st.session_state.baseline_price = 12000.0
            st.session_state.baseline_lifespan = 18
            st.session_state.category = "Electronics"
            st.session_state.monthly_maint = 100.0
            st.session_state.importance_score = 7
            st.session_state.uses_per_month = 24
            st.session_state.usage_unit = "Times/Month"
            st.session_state.lifespan_months = 36
            st.session_state.loan_term = 12
            st.session_state.loan_apr = 12.0
            st.session_state.benchmark_type = "Conservative (Fixed Deposit / Risk-Free)"
            st.session_state.scraper_locked = False
            st.session_state.manual_override = False
            st.rerun()

    st.write("---")
    st.subheader("💵 Monthly Cash Flow & Liquidity Baseline")
    st.caption("Enter your income, core living overhead, and emergency cash reserves to establish your safe spending boundaries.")

    in_col1, in_col2, in_col3, in_col4 = st.columns(4)
    with in_col1:
        income_val = st.number_input(
            f"Monthly Net Income ({curr_sym})",
            min_value=1000.0,
            max_value=5000000.0,
            value=float(st.session_state.monthly_income),
            step=2500.0,
        )
        st.session_state.monthly_income = income_val

    with in_col2:
        expenses_val = st.number_input(
            f"Fixed Living Expenses ({curr_sym})",
            min_value=0.0,
            max_value=income_val * 1.5,
            value=float(st.session_state.fixed_expenses),
            step=1000.0,
        )
        st.session_state.fixed_expenses = expenses_val

    with in_col3:
        emis_val = st.number_input(
            f"Existing Monthly Loans/EMIs ({curr_sym})",
            min_value=0.0,
            max_value=income_val,
            value=float(st.session_state.current_emis),
            step=500.0,
        )
        st.session_state.current_emis = emis_val

    with in_col4:
        savings_val = st.number_input(
            f"Liquid Emergency Savings ({curr_sym})",
            min_value=0.0,
            max_value=10000000.0,
            value=float(st.session_state.emergency_fund),
            step=5000.0,
            help="Total immediately accessible cash in bank accounts / savings. Exclude illiquid retirement or real estate.",
        )
        st.session_state.emergency_fund = savings_val

    # Opportunity Cost & Live Market Index Settings
    st.write("")
    st.markdown("#### 📈 Opportunity Cost & Macro Environment")
    bench_col1, bench_col2 = st.columns([1.5, 2.5])

    market_info = get_cached_market_cagr(
        symbol=str(regional_macro["market_symbol"]),
        fallback_rate=float(regional_macro["default_equity_return"]),
    )
    live_cagr = float(market_info["annualized_return"])

    with bench_col1:
        benchmark_options = [
            "Conservative (Fixed Deposit / Risk-Free)",
            f"Aggressive (Live {regional_macro['market_name']})",
        ]
        # Keep selection consistent
        selected_bench = st.radio(
            "Investment Growth Benchmark",
            options=benchmark_options,
            index=0 if "Conservative" in st.session_state.benchmark_type else 1,
            help="Switches the compound growth rate between sovereign fixed income and equity index returns.",
        )
        st.session_state.benchmark_type = selected_bench

    with bench_col2:
        if "Aggressive" in selected_bench:
            st.info(
                f"📊 **Live Equity Index Active**: Tracking `{regional_macro['market_symbol']}` ({regional_macro['market_name']}). "
                f"**5-Year Annualized CAGR = {live_cagr * 100:.1f}%**. "
                f"({market_info['source']})"
            )
        else:
            risk_free = float(regional_macro["risk_free_rate"])
            st.info(
                f"🛡️ **Conservative Yield Active**: Using standard {regional_macro['label']} risk-free / sovereign yield of "
                f"**{risk_free * 100:.1f}% p.a.** (Zero market volatility assumption)."
            )

    # Financial Telemetry Profile Evaluation
    temp_profile = FinancialProfile(
        monthly_income=st.session_state.monthly_income,
        fixed_expenses=st.session_state.fixed_expenses,
        current_emis=st.session_state.current_emis,
        emergency_fund=st.session_state.emergency_fund,
    )
    buffer_eval = calculate_emergency_buffer_status(temp_profile)
    free_cash_flow = st.session_state.monthly_income - st.session_state.fixed_expenses - st.session_state.current_emis
    dti_pct = (st.session_state.current_emis / max(1.0, st.session_state.monthly_income)) * 100.0
    max_safe_emi = max(0.0, (st.session_state.monthly_income * 0.20) - st.session_state.current_emis)

    st.write("---")
    st.subheader("📊 Financial Health & Liquidity Telemetry")

    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
        st.metric(
            label="Monthly Spending Surplus",
            value=f"{curr_sym}{free_cash_flow:,.2f}",
            delta=f"{(free_cash_flow / max(1.0, st.session_state.monthly_income))*100:.1f}% surplus ratio",
            delta_color="normal" if free_cash_flow > 0 else "inverse",
        )
    with t_col2:
        st.metric(
            label="Debt Capacity Used (DTI)",
            value=f"{dti_pct:.1f}%",
            delta="Safe ceiling: 20.0%",
            delta_color="normal" if dti_pct <= 20.0 else "inverse",
        )
    with t_col3:
        st.metric(
            label="Emergency Savings Runway",
            value=f"{buffer_eval['current_runway_months']:.1f} Months",
            delta=f"Min Safe: 3.0m | Ideal: 6.0m",
            delta_color="normal" if buffer_eval["current_runway_months"] >= 3.0 else "inverse",
        )
    with t_col4:
        st.metric(
            label="Emergency Buffer Health",
            value=buffer_eval["health_status"].split("(")[0].strip(),
            delta=buffer_eval["health_status"].split("(")[-1].replace(")", ""),
            delta_color="normal" if not buffer_eval["is_severely_underfunded"] else "inverse",
        )

    if buffer_eval["is_severely_underfunded"]:
        st.warning(f"⚠️ **Emergency Reserve Notice**: {buffer_eval['advice']}")

    st.write("---")
    if st.button("Proceed to Purchase Details ➔", type="primary", width="stretch"):
        st.session_state.pending_step = WIZARD_STEPS[1]
        st.rerun()


# =========================================================
# STEP 2: PURCHASE DETAILS
# =========================================================
elif st.session_state.current_step == WIZARD_STEPS[1]:
    # Product Type Switcher
    st.subheader("📦 Purchase Specification")
    prod_type_col1, prod_type_col2 = st.columns([1.5, 3])
    with prod_type_col1:
        purchase_type = st.radio(
            "Purchase Format",
            options=["🏷️ One-Time Asset", "🔄 Recurring Subscription"],
            index=1 if st.session_state.is_subscription else 0,
            horizontal=True,
            help="Choose whether this is a lump-sum physical purchase or an ongoing SaaS/streaming/membership commitment.",
        )
        st.session_state.is_subscription = "Recurring Subscription" in purchase_type

    # E-Commerce URL Scraper Section
    with st.expander("🌐 Optional: Autofill via Product Webpage Scraper", expanded=False):
        sc_in_col, sc_btn_col = st.columns([3, 1])
        with sc_in_col:
            url_to_scrape = st.text_input("Product URL", placeholder="https://www.example.com/product/xyz")
        with sc_btn_col:
            st.write("")
            scrape_now = st.button("Extract Data", width="stretch")

        if scrape_now and url_to_scrape:
            with st.spinner("Scraping metadata and pricing via BeautifulSoup..."):
                scrape_res = scrape_product_price(url_to_scrape)
                if scrape_res["success"]:
                    st.session_state.item_name = scrape_res["title"]
                    st.session_state.item_price = float(scrape_res["price"])
                    st.session_state.category = scrape_res.get("category", "Electronics")
                    st.session_state.scraper_locked = True
                    st.session_state.manual_override = False
                    st.success(
                        f"Extracted: **{scrape_res['title']}** at **{curr_sym}{scrape_res['price']:,.2f}** "
                        f"(Category: *{st.session_state.category}*)."
                    )
                    st.rerun()
                else:
                    st.warning(f"Scraper notice: {scrape_res['error']}")

    is_locked = st.session_state.get("scraper_locked", False)
    manual_override = False
    if is_locked:
        override_col1, override_col2 = st.columns([3, 1])
        with override_col1:
            st.info("🔒 **Data Locked**: Fields were populated by the web scraper.")
        with override_col2:
            manual_override = st.toggle("✏️ Manual Override", value=st.session_state.manual_override)
            st.session_state.manual_override = manual_override

    field_disabled = is_locked and not manual_override

    # Full-width product name
    new_item_name = st.text_input(
        "Item Name / Subscription Description",
        value=st.session_state.item_name,
        disabled=field_disabled,
        help="Full title or brand name of the target expense.",
    )
    st.session_state.item_name = new_item_name

    p_col1, p_col2, p_col3 = st.columns(3)
    category_list = ["Electronics", "Fitness", "Furniture", "Fashion", "Appliances", "Vehicles", "Hobbies"]
    cat_idx = category_list.index(st.session_state.category) if st.session_state.category in category_list else 0

    with p_col1:
        new_cat = st.selectbox(
            "Category (Depreciation & Asset Class)",
            category_list,
            index=cat_idx,
            disabled=field_disabled,
        )
        st.session_state.category = new_cat

        if st.session_state.is_subscription:
            sub_fee = st.number_input(
                f"Monthly Subscription Fee ({curr_sym})",
                min_value=1.0,
                value=float(st.session_state.item_price if st.session_state.item_price < 2000 else 49.0),
                step=5.0,
            )
            st.session_state.item_price = sub_fee
            st.session_state.monthly_maint = sub_fee

            # 5-Year Present Value calculation preview
            sub_pv_preview = calculate_subscription_pv_5yr(
                monthly_cost=sub_fee,
                annual_discount_rate=float(regional_macro["risk_free_rate"]),
            )
            st.info(
                f"💡 **5-Year Subscription Truth**: At **{curr_sym}{sub_fee:,.2f}/mo**, you are committing "
                f"**{curr_sym}{sub_pv_preview['nominal_5yr_cost']:,.2f}** in cash over 5 years "
                f"(PV: **{curr_sym}{sub_pv_preview['pv_5yr_commitment']:,.2f}**)."
            )
        else:
            new_price = st.number_input(
                f"Purchase Price ({curr_sym})",
                min_value=10.0,
                value=float(st.session_state.item_price),
                step=500.0,
                disabled=field_disabled,
            )
            st.session_state.item_price = new_price

            new_maint = st.number_input(
                f"Monthly Maintenance / Consumables ({curr_sym})",
                min_value=0.0,
                value=float(st.session_state.monthly_maint),
                step=25.0,
                help="Recurring costs like software, replacement parts, cleaning, or upkeep.",
            )
            st.session_state.monthly_maint = new_maint

    with p_col2:
        new_baseline = st.number_input(
            f"Price of Next Best Alternative ({curr_sym})",
            min_value=0.0,
            value=float(st.session_state.baseline_price),
            step=500.0,
            help="Cost of a functional alternative, certified refurbished model, or budget substitute.",
        )
        st.session_state.baseline_price = new_baseline

        new_baseline_life = st.number_input(
            "Lifespan of Alternative (Months)",
            min_value=1,
            max_value=120,
            value=int(st.session_state.baseline_lifespan),
            step=6,
            help="Expected durability of the cheaper substitute.",
        )
        st.session_state.baseline_lifespan = new_baseline_life

        if not st.session_state.is_subscription:
            new_term = st.slider("Loan Tenure (Months)", min_value=3, max_value=36, value=int(st.session_state.loan_term))
            st.session_state.loan_term = new_term

            new_apr = st.number_input("Loan Interest Rate (APR %)", min_value=0.0, max_value=36.0, value=float(st.session_state.loan_apr), step=0.5)
            st.session_state.loan_apr = new_apr
        else:
            st.session_state.loan_term = 12
            st.session_state.loan_apr = 0.0

    with p_col3:
        new_imp = st.slider("Subjective Importance / Necessity (1-10)", min_value=1, max_value=10, value=int(st.session_state.importance_score))
        st.session_state.importance_score = new_imp

        freq_c1, freq_c2 = st.columns([1.2, 1])
        with freq_c1:
            new_uses = st.number_input("Usage Frequency", min_value=1, max_value=1000, value=int(st.session_state.uses_per_month), step=1)
            st.session_state.uses_per_month = new_uses
        with freq_c2:
            new_unit = st.selectbox(
                "Usage Unit",
                options=["Times/Month", "Hours/Month", "Sessions/Month"],
                index=["Times/Month", "Hours/Month", "Sessions/Month"].index(st.session_state.usage_unit),
            )
            st.session_state.usage_unit = new_unit

        new_lifespan = st.slider(
            "Expected Lifespan / Horizon (Months)",
            min_value=1,
            max_value=120,
            value=int(st.session_state.lifespan_months),
        )
        st.session_state.lifespan_months = new_lifespan

        if not st.session_state.is_subscription:
            resale_val, resale_pct = calculate_dynamic_resale_value(
                st.session_state.category,
                st.session_state.item_price,
                st.session_state.lifespan_months,
            )
            st.caption(f"📉 **Estimated Salvage Value**: **{curr_sym}{resale_val:,.2f}** ({resale_pct*100:.1f}%) at end of lifespan.")

    st.write("---")
    if st.button("🚀 Analyze Verdict & Financial Impact ➔", type="primary", width="stretch"):
        st.session_state.pending_step = WIZARD_STEPS[2]
        st.rerun()


# =========================================================
# STEP 3: AI VERDICT & ANALYSIS
# =========================================================
elif st.session_state.current_step == WIZARD_STEPS[2]:
    # Determine opportunity rate
    market_data = get_cached_market_cagr(
        symbol=str(regional_macro["market_symbol"]),
        fallback_rate=float(regional_macro["default_equity_return"]),
    )
    if "Aggressive" in st.session_state.benchmark_type:
        active_rate = float(market_data["annualized_return"])
    else:
        active_rate = float(regional_macro["risk_free_rate"])

    # Prepare model input
    _, dyn_resale_pct = calculate_dynamic_resale_value(
        st.session_state.category,
        st.session_state.item_price,
        st.session_state.lifespan_months,
    )

    # In subscriptions, treat effective item price as annual commitment for ML model feature scaling
    effective_model_price = (
        st.session_state.item_price * 12.0
        if st.session_state.is_subscription
        else st.session_state.item_price
    )

    input_df = pd.DataFrame(
        [
            {
                "monthly_income": st.session_state.monthly_income,
                "fixed_expenses": st.session_state.fixed_expenses,
                "current_emis": st.session_state.current_emis,
                "item_price": effective_model_price,
                "monthly_maintenance": st.session_state.monthly_maint,
                "resale_value_pct": 0.0 if st.session_state.is_subscription else dyn_resale_pct,
                "category": st.session_state.category,
                "importance_score": st.session_state.importance_score,
                "uses_per_month": st.session_state.uses_per_month,
                "lifespan_months": st.session_state.lifespan_months,
            }
        ]
    )

    pipeline = ml_bundle["pipeline"]
    predicted_class = int(pipeline.predict(input_df)[0])
    predicted_probs = pipeline.predict_proba(input_df)[0]
    confidence_pct = predicted_probs[predicted_class] * 100.0

    # Deterministic Financial Profile & Evaluation
    user_profile = FinancialProfile(
        monthly_income=st.session_state.monthly_income,
        fixed_expenses=st.session_state.fixed_expenses,
        current_emis=st.session_state.current_emis,
        emergency_fund=st.session_state.emergency_fund,
    )

    item_spec = ItemSpec(
        item_price=st.session_state.item_price,
        monthly_maintenance=st.session_state.monthly_maint,
        category=st.session_state.category,
        importance_score=st.session_state.importance_score,
        uses_per_month=st.session_state.uses_per_month,
        lifespan_months=st.session_state.lifespan_months,
        resale_value_pct=0.0 if st.session_state.is_subscription else None,
        baseline_alternative_price=st.session_state.baseline_price,
        baseline_lifespan_months=st.session_state.baseline_lifespan,
        loan_term_months=st.session_state.loan_term,
        loan_apr=st.session_state.loan_apr / 100.0,
        discount_rate=active_rate,
        is_subscription=st.session_state.is_subscription,
        subscription_monthly_fee=st.session_state.item_price if st.session_state.is_subscription else 0.0,
    )

    fin_eval = evaluate_financial_recommendation(
        profile=user_profile,
        item=item_spec,
        recommendation_class=predicted_class,
    )

    post_cf = fin_eval["post_purchase_fcf"]
    marginal = fin_eval["marginal_utility"]
    lifespan_opp = fin_eval["lifespan_opportunity_cost"]
    buffer_info = fin_eval["emergency_buffer"]
    outright_vs_emi = fin_eval["outright_vs_emi"]
    cum_curves = fin_eval["cumulative_curves"]

    # ---------------------------------------------------------
    # High-Impact Decision Banner
    # ---------------------------------------------------------
    banner_config = {
        0: {
            "title": "⛔ RECOMMENDATION: REJECT PURCHASE",
            "bg": "#FEE2E2",
            "border": "#DC2626",
            "color": "#991B1B",
            "summary": "This purchase breaches safe debt limits or offers low utility relative to your budget. Walk away to protect financial stability.",
        },
        1: {
            "title": "🟢 RECOMMENDATION: BUY OUTRIGHT",
            "bg": "#DCFCE7",
            "border": "#16A34A",
            "color": "#166534",
            "summary": "This item is comfortably payable from your single-month spending surplus with ample emergency savings. Paying cash avoids unnecessary interest drag.",
        },
        2: {
            "title": "⏳ RECOMMENDATION: SAVE UP / 72-HOUR COOLING-OFF",
            "bg": "#FEF3C7",
            "border": "#D97706",
            "color": "#92400E",
            "summary": "High risk of an impulse decision or low emergency cushion. Place this purchase in the 72-hour vault to let emotional urge settle.",
        },
        3: {
            "title": "💳 RECOMMENDATION: FINANCE VIA SAFE EMI",
            "bg": "#DBEAFE",
            "border": "#2563EB",
            "color": "#1E40AF",
            "summary": "This is a durable, high-utility asset exceeding single-month surplus. The monthly loan payment safely fits within your 20% debt ceiling.",
        },
    }
    cfg = banner_config[predicted_class]

    st.markdown(
        f"""
        <div style="background-color: {cfg['bg']}; border-left: 6px solid {cfg['border']}; color: {cfg['color']}; padding: 18px 22px; border-radius: 10px; margin-bottom: 20px;">
            <h3 style="margin: 0 0 6px 0; color: {cfg['color']};">{cfg['title']}</h3>
            <p style="margin: 0; font-size: 1.05rem;">{cfg['summary']} (<strong>Model Confidence: {confidence_pct:.1f}%</strong>)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Emergency Buffer Warning Callout (if compromised)
    if buffer_info["is_severely_underfunded"] or buffer_info["is_compromised_by_purchase"]:
        st.warning(
            f"🛡️ **Emergency Buffer Alert**: {buffer_info['advice']} "
            f"(Current liquid savings: **{curr_sym}{buffer_info['current_fund']:,.2f}** vs. "
            f"3-month safe floor of **{curr_sym}{buffer_info['min_safe_buffer']:,.2f}**)."
        )

    # ---------------------------------------------------------
    # Core Telemetry KPI Cards
    # ---------------------------------------------------------
    st.subheader("📊 Key Financial Metrics")
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    with kpi1:
        st.metric(
            label=f"Cost Per {unit_name}",
            value=f"{curr_sym}{fin_eval['cpu']:,.2f}",
            delta=f"{st.session_state.uses_per_month} {unit_name.lower()}s/mo",
            delta_color="off",
        )
    with kpi2:
        st.metric(
            label="True Lifetime Cost (TCO)",
            value=f"{curr_sym}{fin_eval['tco']:,.2f}",
            delta=f"Nominal: {curr_sym}{fin_eval['tco_nominal']:,.2f}",
            delta_color="off",
        )
    with kpi3:
        st.metric(
            label=f"Extra Cost vs. Alternative",
            value=f"{curr_sym}{marginal['marginal_cpu']:,.2f}/{unit_name.lower()}",
            delta=f"+{marginal['premium_cpu_markup_pct']:.0f}% vs {curr_sym}{st.session_state.baseline_price:,.0f} alt",
            delta_color="inverse" if marginal["marginal_cpu"] > 0 else "off",
        )
    with kpi4:
        st.metric(
            label=f"Wealth Lost if Invested",
            value=f"{curr_sym}{lifespan_opp['lifespan_opportunity_cost']:,.2f}",
            delta=f"{st.session_state.lifespan_months}m at {active_rate*100:.1f}%",
            delta_color="inverse",
        )
    with kpi5:
        st.metric(
            label="Remaining Monthly Surplus",
            value=f"{curr_sym}{post_cf['remaining_fcf']:,.2f}/mo",
            delta=f"-{curr_sym}{(post_cf['monthly_maintenance'] + post_cf['effective_emi']):,.2f}/mo drain",
            delta_color="normal" if post_cf["remaining_fcf"] >= 0 else "inverse",
        )

    st.write("---")

    # ---------------------------------------------------------
    # Outright vs. EMI Liquidity Arbitrage Analyzer
    # ---------------------------------------------------------
    if not st.session_state.is_subscription:
        st.subheader("⚖️ Pay Cash vs. Take Loan: Liquidity Arbitrage")
        st.caption("Should you pay cash upfront or take financing to keep your liquidity invested in the market?")

        arb_col1, arb_col2, arb_col3 = st.columns([1.2, 1.2, 1.6])
        with arb_col1:
            st.markdown(
                f"""
                <div class="fintech-card">
                    <h4 style="margin-top:0;">💵 Path A: Pay Outright</h4>
                    <p style="font-size:1.4rem; font-weight:700; margin:4px 0;">{curr_sym}{outright_vs_emi['principal']:,.2f}</p>
                    <p style="color:#64748B; font-size:0.9rem; margin-bottom:0;">
                        • Total Interest Paid: <strong>{curr_sym}0.00</strong><br>
                        • Immediate Cash Required: <strong>{curr_sym}{outright_vs_emi['principal']:,.2f}</strong><br>
                        • Monthly Loan Drag: <strong>{curr_sym}0.00/mo</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with arb_col2:
            st.markdown(
                f"""
                <div class="fintech-card">
                    <h4 style="margin-top:0;">💳 Path B: Take Financing</h4>
                    <p style="font-size:1.4rem; font-weight:700; margin:4px 0;">{curr_sym}{outright_vs_emi['total_emi_paid']:,.2f}</p>
                    <p style="color:#64748B; font-size:0.9rem; margin-bottom:0;">
                        • Total Interest Paid: <strong>{curr_sym}{outright_vs_emi['total_interest_paid']:,.2f}</strong><br>
                        • Monthly Installment: <strong>{curr_sym}{outright_vs_emi['monthly_emi']:,.2f}/mo</strong><br>
                        • Retained Cash Compounded: <strong>{curr_sym}{outright_vs_emi['investment_gains']:,.2f}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with arb_col3:
            verdict_badge_color = "#16A34A" if outright_vs_emi["is_emi_financially_superior"] else "#2563EB"
            st.markdown(
                f"""
                <div class="fintech-card" style="border-left: 5px solid {verdict_badge_color};">
                    <h4 style="margin-top:0; color:{verdict_badge_color};">Verdict: {outright_vs_emi['verdict'].split('(')[0]}</h4>
                    <p style="font-size:0.95rem; color:#334155; margin-bottom:8px;">{outright_vs_emi['summary']}</p>
                    <p style="font-size:0.85rem; color:#64748B; margin-bottom:0;">
                        Opportunity benchmark: <strong>{active_rate*100:.1f}% p.a.</strong> vs Loan APR: <strong>{outright_vs_emi['loan_apr_pct']:.1f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.write("---")

    # ---------------------------------------------------------
    # Visualizations: Cumulative Cost Area Chart & Cash Flow Waterfall
    # ---------------------------------------------------------
    chart_c1, chart_c2 = st.columns([1.1, 0.9])

    with chart_c1:
        st.subheader("📈 Compounding Cumulative Cash Drain")
        st.caption(f"Visualizes cumulative spending over {st.session_state.lifespan_months} months vs. portfolio value if invested.")

        fig_cum = go.Figure()
        # Area for outright or subscription spending
        if st.session_state.is_subscription:
            fig_cum.add_trace(
                go.Scatter(
                    x=cum_curves["months"],
                    y=cum_curves["cumulative_subscription"],
                    mode="lines",
                    name="Cumulative Subscription",
                    line=dict(color="#3B82F6", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(59, 130, 246, 0.15)",
                )
            )
        else:
            fig_cum.add_trace(
                go.Scatter(
                    x=cum_curves["months"],
                    y=cum_curves["cumulative_outright"],
                    mode="lines",
                    name="Cash (Upfront + Maintenance)",
                    line=dict(color="#3B82F6", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(59, 130, 246, 0.12)",
                )
            )
            fig_cum.add_trace(
                go.Scatter(
                    x=cum_curves["months"],
                    y=cum_curves["cumulative_financed"],
                    mode="lines",
                    name="Financed Outflow (EMI + Maint)",
                    line=dict(color="#F59E0B", width=2, dash="dash"),
                )
            )

        # Invested opportunity trace
        fig_cum.add_trace(
            go.Scatter(
                x=cum_curves["months"],
                y=cum_curves["invested_opportunity"],
                mode="lines",
                name=f"Compounded at {active_rate*100:.1f}% p.a.",
                line=dict(color="#10B981", width=2.5),
            )
        )

        fig_cum.update_layout(
            xaxis_title="Timeline (Months)",
            yaxis_title=f"Total Outflow ({curr_sym})",
            height=360,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_cum, width="stretch")

    with chart_c2:
        st.subheader("💧 Monthly Budget Depletion")
        maint_drain = post_cf["maintenance_drain_pct"]
        st.caption(
            f"⚠️ Maintenance permanently consumes **{maint_drain:.1f}%** of your monthly surplus."
        )

        starting_fcf = post_cf["starting_fcf"]
        maint_cost = post_cf["monthly_maintenance"]
        emi_cost = post_cf["effective_emi"]
        rem_fcf = post_cf["remaining_fcf"]

        wf_x = ["Starting Surplus", "Maintenance"]
        wf_y = [starting_fcf, -maint_cost]
        wf_measure = ["relative", "relative"]
        wf_text = [f"{curr_sym}{starting_fcf:,.0f}", f"-{curr_sym}{maint_cost:,.0f}"]

        if emi_cost > 0:
            wf_x.append("Loan Installment")
            wf_y.append(-emi_cost)
            wf_measure.append("relative")
            wf_text.append(f"-{curr_sym}{emi_cost:,.0f}")

        wf_x.append("Remaining Surplus")
        wf_y.append(rem_fcf)
        wf_measure.append("total")
        wf_text.append(f"{curr_sym}{rem_fcf:,.0f}")

        fig_waterfall = go.Figure(
            go.Waterfall(
                name="Monthly Cash Flow",
                orientation="v",
                measure=wf_measure,
                x=wf_x,
                y=wf_y,
                text=wf_text,
                textposition="outside",
                connector={"line": {"color": "#94A3B8", "width": 1.5, "dash": "dot"}},
                decreasing={"marker": {"color": "#EF4444"}},
                increasing={"marker": {"color": "#10B981"}},
                totals={"marker": {"color": "#3B82F6"}},
            )
        )
        fig_waterfall.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=30, b=20),
            yaxis=dict(title=f"Monthly Amount ({curr_sym})"),
        )
        st.plotly_chart(fig_waterfall, width="stretch")

    st.write("---")

    # ---------------------------------------------------------
    # De-Jargonized Section: "Geek Out: See the AI Math"
    # ---------------------------------------------------------
    with st.expander("🤓 Geek Out: See the AI Math & Feature Drivers", expanded=False):
        st.markdown("### How the Machine Learning Model Reached Its Verdict")
        st.write(
            "The Random Forest model evaluated your financial profile and item specifications "
            "against thousands of calibrated consumer spending decisions. Below are the SHAP feature attributions "
            "showing exactly which variables pushed the decision toward or against approval."
        )

        with st.spinner("Calculating SHAP tree explanations..."):
            shap_fig, contributions = generate_shap_explanation(
                artifact_bundle=ml_bundle,
                input_record=input_df,
                target_class=predicted_class,
            )
            st.pyplot(shap_fig)

        top_pos = [c for c in contributions if c["impact"] > 0][:3]
        top_neg = [c for c in contributions if c["impact"] < 0][:3]

        driver_c1, driver_c2 = st.columns(2)
        with driver_c1:
            st.markdown("#### 🟢 Primary Positive Factors")
            for p in top_pos:
                st.markdown(f"- **{p['feature']}**: `+{p['impact']:.3f}` confidence boost")
        with driver_c2:
            st.markdown("#### 🔴 Cautionary / Drag Factors")
            for n in top_neg:
                st.markdown(f"- **{n['feature']}**: `{n['impact']:.3f}` cautionary pull")

        st.markdown("---")
        st.markdown("#### 📐 Mathematical Formulations Applied")
        st.latex(r"TCO_{PV} = Price + \sum_{t=1}^{N} \frac{Maintenance}{(1+i)^t} - \frac{Salvage}{(1+i)^N} + FinancingInterest")
        st.latex(r"EMI = P \times \frac{r(1+r)^n}{(1+r)^n - 1}")
        st.caption("Where $i$ is the monthly discount rate and $r$ is the monthly loan rate.")

    # ---------------------------------------------------------
    # 72-Hour Behavioral Lock Quick Action
    # ---------------------------------------------------------
    if predicted_class in [0, 2] or (confidence_pct < 65.0):
        st.warning("⚠️ **Impulse Quarantine Prompt**: Delay this purchase by 72 hours to allow emotional cognitive friction to work.")
        with st.form("lock_cooling_off_form"):
            st.markdown("#### 🛡️ Cognitive Reflection Prompts")
            refl1 = st.checkbox("I verified that I do not already own an item that serves this functional purpose.")
            refl2 = st.checkbox("I will still find this purchase critical and productive 30 days from today.")
            notes = st.text_area("Why do you want this item right now?", placeholder="E.g., Urge after browsing sale...")

            submit_lock = st.form_submit_button("🔒 Lock Item in 72-Hour Behavioral Vault")
            if submit_lock:
                item_id = add_item_to_cooling_off(
                    item_name=st.session_state.item_name,
                    category=st.session_state.category,
                    item_price=st.session_state.item_price,
                    importance_score=st.session_state.importance_score,
                    lock_hours=72,
                    notes=notes,
                )
                st.success(f"Item locked successfully! Saved to Vault (ID #{item_id}). View it under '🔒 Step 4: 72-Hour Vault'.")


# =========================================================
# STEP 4: 72-HOUR BEHAVIORAL VAULT (3-TIER DASHBOARD)
# =========================================================
elif st.session_state.current_step == WIZARD_STEPS[3]:
    st.subheader("🛡️ 3-Tier Behavioral Vault & History Dashboard")
    st.caption(
        "Behavioral economics demonstrates that delaying non-essential purchases for 72 hours stops over 70% of impulse buying. "
        "Track quarantined items, celebrate wealth saved from abandoned purchases, and review approved capital."
    )

    vault_metrics = get_3tier_vault_metrics()

    # Top KPI Metrics Bar
    kpi_v1, kpi_v2, kpi_v3, kpi_v4 = st.columns([1.3, 1.3, 1.3, 0.8])
    with kpi_v1:
        st.metric(
            label="🏆 Wealth Saved from Impulse Control",
            value=f"{curr_sym}{vault_metrics['total_wealth_saved']:,.2f}",
            delta=f"{vault_metrics['graveyard_count']} items dismissed",
            delta_color="normal",
        )
    with kpi_v2:
        st.metric(
            label="💎 Approved Capital Deployed",
            value=f"{curr_sym}{vault_metrics['total_capital_deployed']:,.2f}",
            delta=f"{vault_metrics['approved_count']} items purchased",
            delta_color="off",
        )
    with kpi_v3:
        st.metric(
            label="⏳ Active Quarantined Capital",
            value=f"{curr_sym}{vault_metrics['active_locked_value']:,.2f}",
            delta=f"{vault_metrics['active_count']} items cooling off",
            delta_color="inverse" if vault_metrics['active_count'] > 0 else "off",
        )
    with kpi_v4:
        st.write("")
        if st.button("🔄 Refresh Vault", width="stretch"):
            st.rerun()

    st.write("---")

    # 3-Tier Tabs
    tab_active, tab_graveyard, tab_approved = st.tabs(
        [
            f"🔒 Active Quarantine ({vault_metrics['active_count']})",
            f"🪦 The Graveyard: Wealth Saved ({vault_metrics['graveyard_count']})",
            f"💎 Approved Capital ({vault_metrics['approved_count']})",
        ]
    )

    # TAB 1: ACTIVE QUARANTINE
    with tab_active:
        active_items = get_active_vault_items()
        if not active_items:
            st.info("The active cooling-off vault is empty. No purchases are currently in quarantine.")
        else:
            for it in active_items:
                with st.container():
                    st.markdown(f"### #{it['id']} {it['item_name']} — **{curr_sym}{it['item_price']:,.2f}**")
                    c1, c2, c3 = st.columns([1.5, 1.5, 1.2])

                    with c1:
                        st.write(f"**Category:** {it['category']}")
                        st.write(f"**Importance:** {it['importance_score']}/10")
                        st.write(f"**Locked At:** `{it['locked_at']}`")

                    with c2:
                        st.write(f"**Unlock Timestamp:** `{it['unlock_at']}`")
                        if it["is_expired"]:
                            st.markdown('<span class="status-badge-unlocked">🔓 COOLDOWN FINISHED: READY TO DECIDE</span>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<span class="status-badge-locked">⏳ LOCKED: {it["time_remaining_str"]}</span>', unsafe_allow_html=True)

                    with c3:
                        st.markdown("**Decision Action:**")
                        b_col, d_col = st.columns(2)
                        with b_col:
                            if st.button("✅ Buy", key=f"buy_{it['id']}", help="Mark as Purchased after deliberation"):
                                update_item_status(it["id"], "PURCHASED")
                                st.rerun()
                        with d_col:
                            if st.button("🗑️ Dismiss", key=f"dismiss_{it['id']}", help="Walk away from purchase and save money"):
                                update_item_status(it["id"], "DISMISSED")
                                st.rerun()

                    if it["notes"]:
                        st.caption(f"📝 Reflection Note: *\"{it['notes']}\"*")
                    st.divider()

    # TAB 2: THE GRAVEYARD
    with tab_graveyard:
        graveyard_items = get_graveyard_items()
        if not graveyard_items:
            st.info("The Graveyard is empty. Whenever you walk away from a quarantined purchase, it will appear here.")
        else:
            st.success(
                f"🎉 **Impulse Prevention Victory**: By dismissing these purchases, you preserved "
                f"**{curr_sym}{vault_metrics['total_wealth_saved']:,.2f}** in capital that would have depreciated!"
            )
            for it in graveyard_items:
                with st.container():
                    st.markdown(
                        f"**#{it['id']} {it['item_name']}** — `{curr_sym}{it['item_price']:,.2f}` "
                        f'<span class="badge-graveyard">Dismissed & Saved</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Category: **{it['category']}** | Quarantined on: `{it['locked_at']}` | "
                        f"Resolved: `{it.get('resolved_at') or 'Dismissed'}`"
                    )
                    if it["notes"]:
                        st.caption(f"Reasoning noted: *\"{it['notes']}\"*")
                    st.divider()

    # TAB 3: APPROVED CAPITAL
    with tab_approved:
        approved_items = get_approved_capital_items()
        if not approved_items:
            st.info("No items have been marked as purchased after the cooling-off period.")
        else:
            st.write(
                f"These **{vault_metrics['approved_count']} items** passed deliberate evaluation and were purchased intentionally."
            )
            for it in approved_items:
                with st.container():
                    st.markdown(
                        f"**#{it['id']} {it['item_name']}** — `{curr_sym}{it['item_price']:,.2f}` "
                        f'<span class="status-badge-unlocked">Deliberate Purchase</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"Category: **{it['category']}** | Importance: **{it['importance_score']}/10** | "
                        f"Locked: `{it['locked_at']}` | Approved: `{it.get('resolved_at') or 'Purchased'}`"
                    )
                    st.divider()
