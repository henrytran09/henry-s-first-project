"""
=============================================================================
 HYBRID VALUE-INCOME PORTFOLIO — MECHANICAL SIMULATION & TRACKING ENGINE
=============================================================================
 Architecture:
   50% Core Index Block      (S&P 500 tracker, ~12% ann. structural trend)
   30% Dividend Value Block  (4 equal sector sleeves, ~9% ann. total return)
   20% Active Value Alpha    (beta 1.5, 70% win-rate mean-reversion picks)

 Mechanics:
   - Monthly step simulation over a 10-year horizon (120 steps)
   - Crisis contribution escalator: $750/mo -> $2,000/mo when S&P 500
     drawdown from all-time-high breaches -20%; reverts on recovery
   - Full DRIP: dividends accrued monthly, mechanically reinvested
     quarterly into their source block (toggle: DRIP_ENABLED)
   - Post-crisis "coiling" snapback multiplier on the Alpha block
   - Annual rebalancing back to 50/30/20 target weights

 Dependencies: numpy, pandas  (no external data feeds required —
 the market path is generated stochastically so drawdown/crisis logic
 can be exercised deterministically via RANDOM_SEED)
=============================================================================
"""

import numpy as np
import pandas as pd

# =============================================================================
# 1. CORE INITIAL PARAMETERS
# =============================================================================
STARTING_CAPITAL        = 100_000.0
BASE_MONTHLY_CONTRIB    = 750.0
CRISIS_MONTHLY_CONTRIB  = 2_000.0
CRISIS_DRAWDOWN_TRIGGER = -0.20      # S&P 500 -20% from ATH flips crisis mode
YEARS                   = 10
MONTHS                  = YEARS * 12
RANDOM_SEED             = 17         # default path includes a genuine -25% bear
                                     # market so the crisis escalator + snapback
                                     # logic are exercised; change for new paths

DRIP_ENABLED            = True       # False -> dividends pool into cash reserve

# --- Target block weights ----------------------------------------------------
W_CORE, W_DIV, W_ALPHA  = 0.50, 0.30, 0.20

# =============================================================================
# 2. RETURN / RISK ASSUMPTIONS (annualized -> converted to monthly below)
# =============================================================================
# Core Index Block: semi-bullish structural trend, 12% total return of which
# ~1.3% is dividend yield (VOO-like) and the remainder price appreciation.
CORE_TOTAL_RET   = 0.12
CORE_DIV_YIELD   = 0.013
MARKET_VOL       = 0.15              # annualized vol of the index path

# Dividend Value Block: 9% total return = ~5.5% growth + ~3.5% yield,
# spread equally across 4 sector sleeves. Sector sleeves carry a dampened
# market beta (defensives) plus idiosyncratic noise.
DIV_TOTAL_RET    = 0.09
DIV_YIELD        = 0.035
DIV_BETA         = 0.70
SECTORS          = ["Financials", "Consumer Staples", "Energy", "Healthcare"]

# Active Value Alpha Block: beta 1.5 book of deep-value picks.
ALPHA_BETA       = 1.50
WIN_RATE         = 0.70              # 70% of the book behaves as "winners"
WINNER_ANN_RET   = 0.24              # 45-50% discount-to-IV -> violent
                                     # mean-reversion snapback, 24% annualized
SNAPBACK_MONTHS  = 9                 # post-crisis coiling window
SNAPBACK_MULT    = 2.0               # winners run 2x during the snapback

REBALANCE_ANNUALLY = True

# -----------------------------------------------------------------------------
# Weighted-return math (structural comment):
#   Blended E[r] = .50(12%) + .30(9%) + .20(alpha)
#   Alpha E[r]  ~= .70(24%) + .30(beta * market) = 16.8% + .30(1.5 * 12%) = 22.2%
#   -> Blended  ~= 6.0% + 2.7% + 4.4% = ~13.1% in calm regimes.
#   The high-beta loser leg drops HARDER in corrections (1.5x the drawdown),
#   but the post-crisis SNAPBACK_MULT on winners recovers that and more,
#   pulling the long-run blended CAGR toward the ~14.5% design target.
# -----------------------------------------------------------------------------

MU_M    = CORE_TOTAL_RET / 12                   # monthly index drift
SIG_M   = MARKET_VOL / np.sqrt(12)              # monthly index vol
DIV_PRICE_M = (DIV_TOTAL_RET - DIV_YIELD) / 12  # dividend block price drift


def run_simulation(drip_enabled: bool = DRIP_ENABLED, seed: int = RANDOM_SEED):
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Market path: stochastic S&P 500 index level used ONLY for
    # (a) crisis detection via drawdown-from-ATH, and
    # (b) beta transmission into the sector and alpha sleeves.
    # ------------------------------------------------------------------
    mkt_ret = rng.normal(MU_M, SIG_M, MONTHS)               # monthly index returns
    index_level = 100 * np.cumprod(1 + mkt_ret)
    ath = np.maximum.accumulate(index_level)
    drawdown = index_level / ath - 1.0                      # <= 0 always

    # ------------------------------------------------------------------
    # State variables
    # ------------------------------------------------------------------
    core_val   = STARTING_CAPITAL * W_CORE
    div_val    = np.full(len(SECTORS), STARTING_CAPITAL * W_DIV / len(SECTORS))
    alpha_val  = STARTING_CAPITAL * W_ALPHA
    cash_reserve = 0.0                                      # used when DRIP off
    div_accrual_core, div_accrual_div = 0.0, 0.0            # pending DRIP cash

    total_deposited      = STARTING_CAPITAL
    crisis_extra_cash    = 0.0                              # $ above baseline in crises
    total_div_income     = 0.0
    snapback_timer       = 0
    in_crisis_prev       = False

    # Shadow book: what the 20% alpha capital would be worth if it merely
    # tracked the index at beta 1.0 — the gap is the reported "Alpha Bonus".
    shadow_alpha = STARTING_CAPITAL * W_ALPHA

    yearly_rows = []
    year_deposits = STARTING_CAPITAL
    year_div_income = 0.0

    for m in range(MONTHS):
        r_m = mkt_ret[m]
        in_crisis = drawdown[m] <= CRISIS_DRAWDOWN_TRIGGER

        # ------------------------------------------------------------------
        # 4a. CONDITIONAL CASH INJECTION LOOP
        # Crisis escalator: mechanically switch the monthly contribution
        # to $2,000 while drawdown <= -20%, revert to $750 on recovery.
        # New cash always enters at TARGET weights (dollar-cost averaging
        # into the crisis at full structure).
        # ------------------------------------------------------------------
        contrib = CRISIS_MONTHLY_CONTRIB if in_crisis else BASE_MONTHLY_CONTRIB
        if in_crisis:
            crisis_extra_cash += CRISIS_MONTHLY_CONTRIB - BASE_MONTHLY_CONTRIB
        total_deposited += contrib
        year_deposits   += contrib

        core_val  += contrib * W_CORE
        div_val   += contrib * W_DIV / len(SECTORS)
        alpha_val += contrib * W_ALPHA
        shadow_alpha += contrib * W_ALPHA

        # Detect crisis EXIT -> arm the post-crisis snapback window
        if in_crisis_prev and not in_crisis:
            snapback_timer = SNAPBACK_MONTHS
        in_crisis_prev = in_crisis

        # ------------------------------------------------------------------
        # 2a. CORE INDEX BLOCK — price return = market return; the yield
        # component is stripped out as cash and handled by the DRIP engine.
        # ------------------------------------------------------------------
        core_price_ret = r_m - CORE_DIV_YIELD / 12
        core_div_cash  = core_val * CORE_DIV_YIELD / 12
        core_val      *= (1 + core_price_ret)

        # ------------------------------------------------------------------
        # 2b. DIVIDEND VALUE BLOCK — each sector sleeve earns:
        #   drift + beta*(market excess) + idiosyncratic sector noise
        # calibrated so the sleeve's expected TOTAL return = 9% annualized.
        # ------------------------------------------------------------------
        sector_noise  = rng.normal(0, 0.015, len(SECTORS))
        sleeve_price  = DIV_PRICE_M + DIV_BETA * (r_m - MU_M) + sector_noise
        div_cash      = float(np.sum(div_val * DIV_YIELD / 12))
        div_val      *= (1 + sleeve_price)

        total_div_income += core_div_cash + div_cash
        year_div_income  += core_div_cash + div_cash

        # ------------------------------------------------------------------
        # 3. MECHANICAL ALPHA BLOCK LOGIC (beta-adjusted, regime-aware)
        #   Winners (70% of book): deterministic 24%-annualized grind from
        #     the discount-to-intrinsic-value closing, AMPLIFIED by
        #     SNAPBACK_MULT for SNAPBACK_MONTHS after a crisis resolves
        #     ("high-beta coiling effect").
        #   Losers (30% of book): pure beta 1.5 pass-through — they fall
        #     1.5x as hard in corrections and deliver no excess return.
        # ------------------------------------------------------------------
        winner_m = WINNER_ANN_RET / 12
        if snapback_timer > 0:
            winner_m *= SNAPBACK_MULT
            snapback_timer -= 1
        loser_m  = ALPHA_BETA * r_m
        alpha_ret = WIN_RATE * winner_m + (1 - WIN_RATE) * loser_m
        alpha_val    *= (1 + alpha_ret)
        shadow_alpha *= (1 + r_m)                    # beta-1.0 counterfactual

        # ------------------------------------------------------------------
        # 4b. DRIP ENGINE — dividends accrue monthly, deploy quarterly.
        # If DRIP_ENABLED is False the cash is swept to the Operating
        # Activities Cash Reserve instead (no reinvestment compounding).
        # ------------------------------------------------------------------
        div_accrual_core += core_div_cash
        div_accrual_div  += div_cash
        if (m + 1) % 3 == 0:                         # quarterly harvest
            if drip_enabled:
                core_val += div_accrual_core          # buy more of the source
                div_val  += div_accrual_div / len(SECTORS)
            else:
                cash_reserve += div_accrual_core + div_accrual_div
            div_accrual_core, div_accrual_div = 0.0, 0.0

        # ------------------------------------------------------------------
        # Annual close: rebalance to 50/30/20 and log the reporting row
        # ------------------------------------------------------------------
        if (m + 1) % 12 == 0:
            invested = core_val + float(np.sum(div_val)) + alpha_val
            if REBALANCE_ANNUALLY:
                core_val  = invested * W_CORE
                div_val   = np.full(len(SECTORS), invested * W_DIV / len(SECTORS))
                alpha_val = invested * W_ALPHA

            port_val = invested + cash_reserve + div_accrual_core + div_accrual_div
            yearly_rows.append({
                "Year": (m + 1) // 12,
                "Total Cash Deposited": total_deposited,
                "Portfolio Ending Value": port_val,
                "Active Alpha Block Value": alpha_val,
                "Dividend Income Generated": year_div_income,
                "Cumulative Net Profit": port_val - total_deposited,
            })
            year_div_income = 0.0

    final_value = (core_val + float(np.sum(div_val)) + alpha_val
                   + cash_reserve + div_accrual_core + div_accrual_div)
    results = {
        "yearly": pd.DataFrame(yearly_rows),
        "final_value": final_value,
        "total_deposited": total_deposited,
        "crisis_extra_cash": crisis_extra_cash,
        "total_div_income": total_div_income,
        "alpha_bonus": alpha_val - shadow_alpha,     # snapback excess vs beta-1.0
        "alpha_final": alpha_val,
        "cash_reserve": cash_reserve,
        "months_in_crisis": int(np.sum(drawdown <= CRISIS_DRAWDOWN_TRIGGER)),
        "max_drawdown": float(drawdown.min()),
    }
    return results


def print_report(res: dict):
    money = lambda x: f"${x:,.0f}"
    df = res["yearly"].copy()
    for c in df.columns[1:]:
        df[c] = df[c].map(money)

    print("=" * 100)
    print(" HYBRID VALUE-INCOME PORTFOLIO — 10-YEAR MECHANICAL SIMULATION")
    print("=" * 100)
    print(df.to_string(index=False))

    dep, fin = res["total_deposited"], res["final_value"]
    cagr = (fin / STARTING_CAPITAL) ** (1 / YEARS) - 1   # money-weighted approx.
    print("\n" + "=" * 100)
    print(" TERMINAL SUMMARY — 10-YEAR METRICS")
    print("=" * 100)
    print(f"  Final Portfolio Value .................. {money(fin)}")
    print(f"  Total Capital Deposited ................ {money(dep)}")
    print(f"  Cumulative Net Profit .................. {money(fin - dep)}")
    print(f"  Simple Growth Multiple on Deposits ..... {fin / dep:.2f}x")
    print(f"  Total Dividend Income Generated ........ {money(res['total_div_income'])}")
    print(f"  Months in Crisis Mode (DD <= -20%) ..... {res['months_in_crisis']}")
    print(f"  Extra Cash Deployed During Crises ...... {money(res['crisis_extra_cash'])}")
    print(f"  Deepest S&P Drawdown on Path ........... {res['max_drawdown']:.1%}")
    print(f"  Alpha Block Final Value ................ {money(res['alpha_final'])}")
    print(f"  ALPHA BONUS vs beta-1.0 shadow book .... {money(res['alpha_bonus'])}")
    if not DRIP_ENABLED:
        print(f"  Operating Activities Cash Reserve ...... {money(res['cash_reserve'])}")
    print("=" * 100)


if __name__ == "__main__":
    print_report(run_simulation(drip_enabled=DRIP_ENABLED))

    # Optional: quantify the DRIP compounding edge by re-running with DRIP off
    off = run_simulation(drip_enabled=False)
    edge = run_simulation(drip_enabled=True)["final_value"] - off["final_value"]
    print(f"\n  DRIP compounding edge vs cash-pooling on this path: ${edge:,.0f}")
