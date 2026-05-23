"""
src/tools/medicaid_tools.py
────────────────────────────
Custom LangChain tools for Medicaid domain logic.

WHAT ARE LANGCHAIN TOOLS?
Tools are functions that can be called by an LLM-based agent.
They follow a standard interface: name, description, and a callable.
The LLM reads the description to decide when to use each tool.

These tools demonstrate the Tool pattern in LangChain, even though
in our main workflow (LangGraph), we use nodes instead of tool-calling.
You can wire these into a LangChain agent or LangGraph tool-calling node.

USAGE EXAMPLE:
    from src.tools.medicaid_tools import fpl_calculator_tool, eligibility_screener_tool
    
    # Use directly
    result = fpl_calculator_tool.invoke({"annual_income": 25000, "household_size": 3})
"""

from langchain_core.tools import tool


# ─────────────────────────────────────────────────────────────
# TOOL 1: FPL CALCULATOR
# ─────────────────────────────────────────────────────────────
@tool
def fpl_calculator(annual_income: float, household_size: int) -> str:
    """
    Calculate what percentage of the Federal Poverty Level (FPL) a household's
    income represents. This is used to determine Medicaid eligibility.

    Args:
        annual_income: The household's total annual gross income in USD
        household_size: Total number of people in the household

    Returns:
        A string describing the FPL percentage and basic Medicaid eligibility hint
    """
    # 2024 FPL guidelines (contiguous 48 states)
    fpl_guidelines = {
        1: 15060,
        2: 20440,
        3: 25820,
        4: 31200,
        5: 36580,
        6: 41960,
        7: 47340,
        8: 52720,
    }

    # For households larger than 8, add $5,380 per additional person
    if household_size > 8:
        base = fpl_guidelines[8]
        extra = (household_size - 8) * 5380
        fpl_100 = base + extra
    else:
        fpl_100 = fpl_guidelines.get(household_size, fpl_guidelines[8])

    fpl_percentage = (annual_income / fpl_100) * 100

    # Build eligibility assessment
    lines = [
        f"📊 FPL Analysis for Household of {household_size}:",
        f"   Annual Income: ${annual_income:,.0f}",
        f"   100% FPL for this household: ${fpl_100:,}",
        f"   Your income is: {fpl_percentage:.1f}% of FPL",
        "",
    ]

    if fpl_percentage <= 100:
        lines.append("✅ LIKELY ELIGIBLE: Income is at or below 100% FPL.")
        lines.append("   You likely qualify for Medicaid in most states.")
    elif fpl_percentage <= 138:
        lines.append("✅ LIKELY ELIGIBLE: Income is between 100-138% FPL.")
        lines.append("   You likely qualify in Medicaid expansion states (40 states + DC).")
        lines.append("   In non-expansion states, eligibility depends on other factors.")
    elif fpl_percentage <= 200:
        lines.append("⚠️  POSSIBLY ELIGIBLE: Income is between 138-200% FPL.")
        lines.append("   Children and pregnant women may qualify in many states.")
        lines.append("   Adults may qualify for subsidized Marketplace insurance.")
    elif fpl_percentage <= 400:
        lines.append("❌ LIKELY NOT ELIGIBLE for standard Medicaid.")
        lines.append("   You may qualify for Marketplace subsidies (ACA plans).")
    else:
        lines.append("❌ OVER INCOME: Income exceeds 400% FPL.")
        lines.append("   Medicaid eligibility is unlikely based on income alone.")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# TOOL 2: STATE MEDICAID EXPANSION CHECKER
# ─────────────────────────────────────────────────────────────
@tool
def check_medicaid_expansion(state_name: str) -> str:
    """
    Check whether a specific U.S. state has expanded Medicaid under the ACA.
    Expansion states cover adults up to 138% FPL; non-expansion states have
    stricter eligibility criteria for adults.

    Args:
        state_name: Full state name or two-letter abbreviation (e.g., "California" or "CA")

    Returns:
        String indicating expansion status and income threshold for the state
    """
    # States that have adopted Medicaid expansion (as of 2024)
    expansion_states = {
        "AL": False, "AK": True, "AZ": True, "AR": True, "CA": True,
        "CO": True, "CT": True, "DE": True, "FL": False, "GA": True,
        "HI": True, "ID": True, "IL": True, "IN": True, "IA": True,
        "KS": False, "KY": True, "LA": True, "ME": True, "MD": True,
        "MA": True, "MI": True, "MN": True, "MS": False, "MO": True,
        "MT": True, "NE": True, "NV": True, "NH": True, "NJ": True,
        "NM": True, "NY": True, "NC": True, "ND": True, "OH": True,
        "OK": True, "OR": True, "PA": True, "RI": True, "SC": False,
        "SD": True, "TN": False, "TX": False, "UT": True, "VT": True,
        "VA": True, "WA": True, "WV": True, "WI": False, "WY": False,
        "DC": True,
    }

    # State name to abbreviation mapping
    name_to_abbr = {
        "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
        "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
        "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
        "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
        "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
        "massachusetts": "MA", "michigan": "MI", "minnesota": "MN",
        "mississippi": "MS", "missouri": "MO", "montana": "MT", "nebraska": "NE",
        "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
        "new mexico": "NM", "new york": "NY", "north carolina": "NC",
        "north dakota": "ND", "ohio": "OH", "oklahoma": "OK", "oregon": "OR",
        "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
        "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
        "vermont": "VT", "virginia": "VA", "washington": "WA",
        "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
        "district of columbia": "DC", "washington dc": "DC",
    }

    # Normalize input
    cleaned = state_name.strip().upper()
    if len(cleaned) != 2:
        cleaned = name_to_abbr.get(state_name.strip().lower(), "")
        if not cleaned:
            return f"Could not find state: '{state_name}'. Please use full state name or 2-letter abbreviation."

    if cleaned not in expansion_states:
        return f"State abbreviation '{cleaned}' not recognized."

    has_expanded = expansion_states[cleaned]

    if has_expanded:
        return (
            f"✅ {cleaned} HAS expanded Medicaid under the ACA.\n"
            f"   Adults under 65 with income up to 138% FPL (~$20,783/yr for 1 person) qualify.\n"
            f"   Apply at your state's Medicaid website or Healthcare.gov."
        )
    else:
        return (
            f"❌ {cleaned} has NOT expanded Medicaid.\n"
            f"   Adults without children or disabilities may not qualify unless income is very low.\n"
            f"   Check your state's Medicaid website for specific income limits.\n"
            f"   You may qualify for an ACA Marketplace plan with subsidies."
        )


# ─────────────────────────────────────────────────────────────
# TOOL 3: COVERAGE CHECKER
# ─────────────────────────────────────────────────────────────
@tool
def check_medicaid_coverage(service_type: str) -> str:
    """
    Check whether a healthcare service is typically covered by Medicaid.
    Returns coverage status (mandatory vs. optional) and notes.

    Args:
        service_type: The healthcare service to look up 
                      (e.g., "dental", "mental health", "vision", "prescription drugs")

    Returns:
        Coverage information for that service type
    """
    service_info = {
        "dental": {
            "children": "✅ MANDATORY for children under 21 (via EPSDT). Includes preventive, restorative, and emergency care.",
            "adults": "⚠️ OPTIONAL for adults. Coverage varies: ~17 states have comprehensive coverage, ~15 have emergency only, rest have none.",
        },
        "mental health": {
            "all": "✅ MANDATORY in all states. Federal parity law requires mental health benefits equal to medical benefits. Includes therapy, inpatient psychiatric care, crisis services, and medication management.",
        },
        "substance use": {
            "all": "✅ MANDATORY in all states. Includes MAT (methadone, buprenorphine), residential treatment, outpatient counseling, and peer support.",
        },
        "vision": {
            "children": "✅ MANDATORY for children under 21 (via EPSDT).",
            "adults": "⚠️ OPTIONAL for adults. Most states cover some vision services.",
        },
        "prescription drugs": {
            "all": "✅ OPTIONAL but covered by ALL 50 states. Includes most FDA-approved drugs with very low copays ($1-$4).",
        },
        "hospital": {
            "all": "✅ MANDATORY. Both inpatient and outpatient hospital services are covered.",
        },
        "pregnancy": {
            "all": "✅ MANDATORY. Includes all prenatal care, labor, delivery, and 12 months postpartum care.",
        },
        "transportation": {
            "all": "✅ MANDATORY. Non-emergency medical transportation (NEMT) to appointments is required.",
        },
        "long term care": {
            "all": "✅ MANDATORY for nursing facility care for adults 21+. HCBS waiver services are optional but widely available.",
        },
        "therapy": {
            "all": "⚠️ OPTIONAL but widely covered. Physical therapy, occupational therapy, and speech therapy coverage varies by state.",
        },
    }

    # Find matching service
    query = service_type.lower().strip()
    matched_key = None
    for key in service_info:
        if key in query or query in key:
            matched_key = key
            break

    if not matched_key:
        return (
            f"No specific information found for '{service_type}'.\n"
            f"Commonly searched services: dental, mental health, substance use, vision, "
            f"prescription drugs, hospital, pregnancy, transportation, long-term care, therapy.\n"
            f"Check with your state Medicaid office for definitive coverage details."
        )

    info = service_info[matched_key]
    lines = [f"📋 Medicaid Coverage — {matched_key.title()}:", ""]

    if "all" in info:
        lines.append(info["all"])
    else:
        if "children" in info:
            lines.append(f"Children: {info['children']}")
        if "adults" in info:
            lines.append(f"Adults:   {info['adults']}")

    lines.append("")
    lines.append("Note: Coverage details vary by state. Verify with your state Medicaid office.")
    return "\n".join(lines)
