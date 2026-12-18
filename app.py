"""
Parcl Co. Limited — AI Buyer Segmentation & Investment Intelligence Dashboard
Machine Learning Based Buyer Segmentation for Real Estate Market Intelligence
Built for Unified Mentor × Parcl Co. Limited Capstone Project
"""

import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Parcl BI | Buyer Segmentation Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 2. CONSTANTS, COLOR PALETTES & GEO MAPPINGS
# -----------------------------------------------------------------------------
MODEL_OPTIONS = {
    "Strategic Segments (k=4 | MinMax)": {
        "col": "segment_mm4",
        "id_col": "cluster_mm4",
        "sil": "0.2967",
        "ari": "0.8980",
        "tag": "Primary Recommended",
        "desc": "Cleanest strategic grouping validated by Ward Hierarchical Clustering (ARI = 0.8980). Driven by International status, Investment purpose, and Loan financing.",
    },
    "Granular Sub-Segments (k=6 | MinMax)": {
        "col": "segment_mm6",
        "id_col": "cluster_mm6",
        "sil": "0.3711",
        "ari": "0.8679",
        "tag": "Highest Silhouette",
        "desc": "Splits Domestic Investors and International Buyers by Loan vs Self-Funded status, achieving the peak Silhouette Score (0.3711).",
    },
    "Behavioral Value (k=4 | Standard)": {
        "col": "segment_std4",
        "id_col": "cluster_std4",
        "sil": "0.1279",
        "ari": "0.1893",
        "tag": "High-Value Discovery",
        "desc": "Exposes spending intensity, unit volume, office tilt, and satisfaction extremes — cleanly isolating all 51 bulk buyers from C0001–C0200.",
    },
}

PALETTE_MM4 = {
    "Domestic Self-Funded Home": "#0284C7",
    "Domestic Investors": "#0D9488",
    "International Buyers": "#EA580C",
    "Domestic Loan-Backed Home": "#6D28D9",
}

PALETTE_MM6 = {
    "Domestic Self-Funded Home": "#0284C7",
    "Domestic Loan-Backed Home": "#6D28D9",
    "Domestic Self-Funded Investors": "#0D9488",
    "Domestic Loan-Backed Investors": "#14B8A6",
    "Intl Self-Funded Buyers": "#EA580C",
    "Intl Loan-Backed Buyers": "#F59E0B",
}

PALETTE_STD4 = {
    "High-Volume Bulk Buyers": "#DC2626",
    "Premium / Office-Tilt Buyers": "#D97706",
    "High-Satisfaction Core": "#0D9488",
    "Low-Satisfaction Core": "#334155",
}

ALL_COLORS = {**PALETTE_MM4, **PALETTE_MM6, **PALETTE_STD4}

COUNTRY_TO_ISO = {
    "USA": "USA",
    "UK": "GBR",
    "Canada": "CAN",
    "Germany": "DEU",
    "France": "FRA",
    "Belgium": "BEL",
    "Mexico": "MEX",
    "Australia": "AUS",
    "Russia": "RUS",
    "Denmark": "DNK",
}

US_STATE_TO_CODE = {
    "Arizona": "AZ",
    "California": "CA",
    "Colorado": "CO",
    "Florida": "FL",
    "Georgia": "GA",
    "Kansas": "KS",
    "Nevada": "NV",
    "New York": "NY",
    "Ohio": "OH",
    "Oregon": "OR",
    "Texas": "TX",
    "Utah": "UT",
    "Virginia": "VA",
    "Washington": "WA",
    "Wyoming": "WY",
}

# Crisp Lucide-style inline SVG icons (stroke-based, single clean path set)
SVG_ICONS = {
    "users": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "dollar": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "chart": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "building": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="2" width="16" height="20" rx="2" ry="2"/><path d="M9 22v-4h6v4"/><path d="M8 6h.01M16 6h.01M12 6h.01M12 10h.01M12 14h.01M16 10h.01M16 14h.01M8 10h.01M8 14h.01"/></svg>',
    "star": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    "home": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "landmark": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="3" y1="22" x2="21" y2="22"/><line x1="6" y1="18" x2="6" y2="11"/><line x1="10" y1="18" x2="10" y2="11"/><line x1="14" y1="18" x2="14" y2="11"/><line x1="18" y1="18" x2="18" y2="11"/><polygon points="12 2 20 7 4 7"/></svg>',
    "trending": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>',
    "globe": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
    "layers": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "alert": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "award": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>',
    "briefcase": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>',
}

SEGMENT_META = {
    "Domestic Self-Funded Home": {
        "icon": "home",
        "tag": "Core Revenue Engine",
        "summary": "Cash/self-funded US home buyers representing the single largest share of clients and revenue.",
        "action": "Offer loyalty upgrade bundles, referral incentives, and early access to newly released residential towers.",
    },
    "Domestic Loan-Backed Home": {
        "icon": "landmark",
        "tag": "Mortgage-Sensitive",
        "summary": "US residential buyers relying 100% on financing to acquire apartments and homes.",
        "action": "Partner with mortgage lenders for pre-approved rate buydowns, flexible down-payment plans, and closing-cost credits.",
    },
    "Domestic Investors": {
        "icon": "trending",
        "tag": "ROI-Focused Portfolio",
        "summary": "US buyers explicitly purchasing for investment appreciation and rental yields (~38% financed).",
        "action": "Deliver rental-yield projections, multi-unit portfolio discounts, and property-management tie-ins.",
    },
    "Domestic Self-Funded Investors": {
        "icon": "trending",
        "tag": "All-Cash Yield",
        "summary": "US cash investors seeking frictionless closing and steady asset returns.",
        "action": "Fast-track closing workflows and pitch bulk apartment/office packs in high-demand towers.",
    },
    "Domestic Loan-Backed Investors": {
        "icon": "landmark",
        "tag": "Leveraged Investors",
        "summary": "US investors leveraging debt to expand multi-unit real estate holdings.",
        "action": "Share DSCR-friendly financing packages and commercial-rate advisory services.",
    },
    "International Buyers": {
        "icon": "globe",
        "tag": "Cross-Border Growth",
        "summary": "Global buyers across 9 non-US countries led by UK (95), Canada (85), Germany (56), and France (53).",
        "action": "Deploy virtual 3D tower tours, multi-currency FX assistance, and dedicated cross-border legal desks.",
    },
    "Intl Self-Funded Buyers": {
        "icon": "globe",
        "tag": "Global Cash",
        "summary": "International buyers purchasing outright without domestic financing friction.",
        "action": "Highlight turnkey global ownership, digital KYC onboarding, and tax-advisory webinars.",
    },
    "Intl Loan-Backed Buyers": {
        "icon": "briefcase",
        "tag": "Global Financed",
        "summary": "Cross-border clients combining international ownership with loan products (highest company share: 7.6%).",
        "action": "Provide international mortgage brokerage partnerships and concierge corporate relocation services.",
    },
    "High-Volume Bulk Buyers": {
        "icon": "layers",
        "tag": "VIP Whale Cohort",
        "summary": "All 51 clients originate from C0001–C0200, averaging 7.29 units and $2.40M spend each (nearly 2x avg).",
        "action": "Assign dedicated key-account managers, VIP pre-launch allocations, and tiered volume rebates.",
    },
    "Premium / Office-Tilt Buyers": {
        "icon": "building",
        "tag": "Commercial & Luxury",
        "summary": "Highest average ticket ($409.9K/unit) with elevated office exposure (26% vs ~15% baseline).",
        "action": "Cross-sell premium Grade-A office suites and bespoke interior fit-out packages.",
    },
    "High-Satisfaction Core": {
        "icon": "award",
        "tag": "Brand Advocates",
        "summary": "Satisfied residential-heavy core (avg rating 4.18/5) delivering steady repeat volume.",
        "action": "Activate ambassador/client-referral rewards (currently only 9.6% of clients arrive via Client referrals).",
    },
    "Low-Satisfaction Core": {
        "icon": "alert",
        "tag": "Retention Priority",
        "summary": "Largest behavioral group (701 clients, $826.2M) with critically low satisfaction (avg 1.61/5).",
        "action": "Launch immediate post-sale service recovery surveys, maintenance audits, and proactive relationship outreach.",
    },
}

# Interactive Brand Logos (inline SVG with zero external URL dependency)
PARCL_LOGO_MAIN = (
    '<div class="parcl-logo-wrap">'
    '<svg class="parcl-logo-svg" width="54" height="54" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs>'
    '<linearGradient id="pg1" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#0D9488"/>'
    '<stop offset="100%" stop-color="#0284C7"/>'
    '</linearGradient>'
    '<linearGradient id="pg2" x1="0" y1="64" x2="64" y2="0" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#F59E0B"/>'
    '<stop offset="100%" stop-color="#FDE68A"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="64" height="64" rx="16" fill="url(#pg1)"/>'
    '<path d="M18 46V26L28 20V46H18Z" fill="#FFFFFF" fill-opacity="0.95"/>'
    '<path d="M31 46V15L42 21V46H31Z" fill="#FFFFFF"/>'
    '<path d="M44 46V30L50 33V46H44Z" fill="#FFFFFF" fill-opacity="0.72"/>'
    '<rect x="14" y="46" width="38" height="3.2" rx="1.6" fill="url(#pg2)"/>'
    '<circle cx="48" cy="18" r="4.5" fill="url(#pg2)"/>'
    '<circle cx="36.5" cy="26" r="1.8" fill="#0D9488"/>'
    '<circle cx="36.5" cy="33" r="1.8" fill="#0D9488"/>'
    '<circle cx="23" cy="31" r="1.7" fill="#0284C7"/>'
    '</svg>'
    '</div>'
)

PARCL_LOGO_SIDEBAR = (
    '<svg class="sidebar-logo-svg" width="38" height="38" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="spg" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#14B8A6"/><stop offset="100%" stop-color="#0284C7"/></linearGradient></defs>'
    '<rect width="64" height="64" rx="16" fill="url(#spg)"/>'
    '<path d="M18 46V26L28 20V46H18Z" fill="#FFFFFF" fill-opacity="0.9"/>'
    '<path d="M31 46V15L42 21V46H31Z" fill="#FFFFFF"/>'
    '<path d="M44 46V30L50 33V46H44Z" fill="#FFFFFF" fill-opacity="0.72"/>'
    '<rect x="14" y="46" width="38" height="3" rx="1.5" fill="#F59E0B"/>'
    '<circle cx="48" cy="18" r="4" fill="#FBBF24"/>'
    '</svg>'
)

# -----------------------------------------------------------------------------
# 3. CUSTOM CSS (Clean Executive SaaS Design + Interactive Animations)
# -----------------------------------------------------------------------------
def inject_css():
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: #F4F7FB;
        color: #0F172A;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] span {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
    section[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        border-color: #475569 !important;
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #334155 !important;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 4px 14px 4px;
        border-bottom: 1px solid rgba(148,163,184,0.22);
        margin-bottom: 14px;
    }
    .sidebar-logo-svg {
        transition: transform 0.35s cubic-bezier(.22,1,.36,1), filter 0.35s ease;
        flex-shrink: 0;
    }
    .sidebar-brand:hover .sidebar-logo-svg {
        transform: scale(1.08) rotate(-4deg);
        filter: drop-shadow(0 6px 14px rgba(20,184,166,0.5));
    }
    .sidebar-brand-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .sidebar-brand-sub {
        font-size: 0.70rem;
        font-weight: 500;
        color: #94A3B8;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #152C4A 55%, #0D4F5C 100%);
        border-radius: 18px;
        padding: 22px 28px;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        margin-bottom: 18px;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
        border: 1px solid rgba(255,255,255,0.08);
        flex-wrap: wrap;
    }
    .hero-left {
        display: flex;
        align-items: center;
        gap: 18px;
    }
    .parcl-logo-wrap {
        cursor: pointer;
    }
    .parcl-logo-svg {
        transition: transform 0.4s cubic-bezier(.22,1,.36,1), filter 0.4s ease;
        border-radius: 16px;
    }
    .parcl-logo-wrap:hover .parcl-logo-svg {
        transform: scale(1.09) rotate(-4deg);
        filter: drop-shadow(0 8px 20px rgba(20, 184, 166, 0.55));
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(20, 184, 166, 0.18);
        border: 1px solid rgba(94, 234, 212, 0.35);
        color: #99F6E4;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .pulse-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #2DD4BF;
        display: inline-block;
        animation: pulseGlow 2s infinite;
    }
    @keyframes pulseGlow {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(1.3); }
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
        color: #FFFFFF;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.87rem;
        color: #CBD5E1;
        margin: 4px 0 0 0;
    }
    .hero-badges {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        align-items: center;
    }
    .hero-pill {
        background: rgba(255,255,255,0.10);
        border: 1px solid rgba(255,255,255,0.16);
        border-radius: 12px;
        padding: 8px 14px;
        text-align: center;
        backdrop-filter: blur(8px);
        transition: transform 0.25s ease, background 0.25s ease;
    }
    .hero-pill:hover {
        transform: translateY(-2px);
        background: rgba(255,255,255,0.16);
    }
    .hero-pill-val {
        font-size: 0.95rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .hero-pill-lbl {
        font-size: 0.66rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 10px rgba(15,23,42,0.04);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        height: 100%;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 22px rgba(15,23,42,0.09);
        border-color: #94A3B8;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-icon-box {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        transition: transform 0.25s ease;
    }
    .kpi-card:hover .kpi-icon-box {
        transform: scale(1.1);
    }
    .kpi-value {
        font-size: 1.58rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.76rem;
        color: #475569;
        margin-top: 6px;
    }

    /* Section Headers */
    .sec-head {
        display: flex;
        align-items: center;
        gap: 9px;
        margin: 14px 0 10px 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.015em;
    }
    .sec-head-icon {
        width: 28px;
        height: 28px;
        border-radius: 8px;
        background: #E0F2FE;
        color: #0284C7;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }

    /* Segment Persona Cards */
    .seg-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--accent, #0D9488);
        border-radius: 14px;
        padding: 15px 16px;
        box-shadow: 0 2px 10px rgba(15,23,42,0.04);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        margin-bottom: 12px;
        height: 100%;
    }
    .seg-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 24px rgba(15,23,42,0.09);
    }
    .seg-card-head {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }
    .seg-icon-badge {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .seg-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .seg-tag {
        font-size: 0.67rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.9;
    }
    .seg-metrics {
        display: flex;
        justify-content: space-between;
        font-size: 0.80rem;
        color: #334155;
        background: #F8FAFC;
        border-radius: 8px;
        padding: 7px 10px;
        margin: 8px 0;
    }
    .seg-desc {
        font-size: 0.78rem;
        color: #475569;
        line-height: 1.45;
        margin-bottom: 8px;
    }
    .seg-bar-bg {
        background: #E2E8F0;
        border-radius: 999px;
        height: 6px;
        width: 100%;
        overflow: hidden;
    }
    .seg-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .seg-action {
        margin-top: 9px;
        font-size: 0.75rem;
        color: #0F172A;
        background: #F1F5F9;
        border-left: 3px solid var(--accent, #0D9488);
        padding: 6px 9px;
        border-radius: 0 6px 6px 0;
        line-height: 1.4;
    }

    /* Info / Callout Box */
    .callout-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 12px;
        padding: 13px 16px;
        font-size: 0.84rem;
        color: #334155;
        margin-bottom: 14px;
        box-shadow: 0 1px 6px rgba(15,23,42,0.03);
    }

    /* Spotlight Client Card */
    .spotlight-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
        border-radius: 16px;
        padding: 20px 22px;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 10px 24px rgba(15,23,42,0.15);
    }
    .spotlight-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
        gap: 10px;
        margin-top: 14px;
    }
    .spot-stat {
        background: rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 9px 11px;
    }
    .spot-stat-lbl {
        font-size: 0.67rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .spot-stat-val {
        font-size: 0.98rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-top: 2px;
    }

    /* Clean Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #FFFFFF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 6px rgba(15,23,42,0.03);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        font-size: 0.85rem;
        color: #475569;
        border: none !important;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: #0F172A !important;
        color: #FFFFFF !important;
    }

    /* Hide default footer/menu noise */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_html(html_str: str):
    """Strip leading whitespace per line so Markdown never treats HTML as code blocks."""
    cleaned = "\n".join(line.strip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def kpi_card_html(label, value, delta_text, icon_key, bg_tint, fg_color):
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["chart"])
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-top">'
        f'<span class="kpi-label">{label}</span>'
        f'<span class="kpi-icon-box" style="background:{bg_tint};color:{fg_color};">{icon_svg}</span>'
        f'</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{delta_text}</div>'
        f'</div>'
    )


def section_header(title, icon_key="chart", bg="#E0F2FE", fg="#0284C7"):
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["chart"])
    render_html(
        f'<div class="sec-head">'
        f'<span class="sec-head-icon" style="background:{bg};color:{fg};">{icon_svg}</span>'
        f'<span>{title}</span>'
        f'</div>'
    )


def style_fig(fig, height=380):
    has_title = bool(fig.layout.title and fig.layout.title.text)
    layout_kwargs = dict(
        template="plotly_white",
        height=height,
        margin=dict(l=18, r=18, t=46 if has_title else 34, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
    )
    if has_title:
        layout_kwargs["title"] = dict(
            text=fig.layout.title.text,
            font=dict(size=14, color="#0F172A"),
        )
    else:
        layout_kwargs["title"] = dict(text="")
    fig.update_layout(**layout_kwargs)
    return fig


def fmt_money(val):
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.1f}M"
    if val >= 1e3:
        return f"${val / 1e3:.0f}K"
    return f"${val:,.0f}"


# -----------------------------------------------------------------------------
# 4. DATA LOADING (Cached + Graceful Fallback)
# -----------------------------------------------------------------------------
@st.cache_data
def load_segmentation_data():
    csv_path = "buyer_segmentation_final.csv"
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    df["country_iso"] = df["country"].map(COUNTRY_TO_ISO)
    df["state_code"] = np.where(df["country"] == "USA", df["region"].map(US_STATE_TO_CODE), None)
    df["full_name"] = df["first_name"].astype(str) + " " + df["last_name"].astype(str)
    return df


@st.cache_data
def load_properties_data():
    prop_path = "properties.csv"
    if not os.path.exists(prop_path):
        return None
    p = pd.read_csv(prop_path)
    for col in ["transaction_date", "unit_category", "sale_price", "listing_status", "client_ref"]:
        if col in p.columns:
            p[col] = p[col].astype(str).str.strip()
    p["transaction_date"] = pd.to_datetime(p["transaction_date"], format="%m-%d-%Y", errors="coerce")
    p["sale_price"] = (
        p["sale_price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
    )
    p["price_per_sqft"] = (p["sale_price"] / p["floor_area_sqft"]).round(2)
    p["year_month"] = p["transaction_date"].dt.to_period("M").astype(str)
    return p


# -----------------------------------------------------------------------------
# 5. MAIN APP
# -----------------------------------------------------------------------------
def main():
    inject_css()

    df = load_segmentation_data()
    if df is None:
        st.error(
            "File `buyer_segmentation_final.csv` not found in the current folder. "
            "Place `app.py` inside the same folder where Jupyter exported `buyer_segmentation_final.csv` and rerun."
        )
        st.stop()

    props_df = load_properties_data()

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        render_html(
            f'<div class="sidebar-brand">'
            f'{PARCL_LOGO_SIDEBAR}'
            f'<div>'
            f'<div class="sidebar-brand-title">PARCL BI</div>'
            f'<div class="sidebar-brand-sub">Buyer Intelligence Suite</div>'
            f'</div>'
            f'</div>'
        )

        st.markdown("**Clustering Model**")
        model_label = st.selectbox(
            "Select Segmentation View",
            list(MODEL_OPTIONS.keys()),
            index=0,
            label_visibility="collapsed",
        )
        model_cfg = MODEL_OPTIONS[model_label]
        seg_col = model_cfg["col"]

        st.markdown("---")
        st.markdown("**Filter Controls**")

        # Country filter (PRD required)
        all_countries = sorted(df["country"].dropna().unique().tolist())
        sel_countries = st.multiselect("Country", all_countries, default=all_countries)

        # Region filter cascades dynamically from selected countries (PRD required)
        avail_regions = sorted(
            df[df["country"].isin(sel_countries)]["region"].dropna().unique().tolist()
        ) if sel_countries else []
        sel_regions = st.multiselect(
            "Region (blank = all in selected countries)",
            avail_regions,
            default=[],
        )

        # Acquisition purpose filter (PRD required)
        all_purposes = sorted(df["acquisition_purpose"].dropna().unique().tolist())
        sel_purposes = st.multiselect("Acquisition Purpose", all_purposes, default=all_purposes)

        # Client type filter (PRD required)
        all_types = sorted(df["client_type"].dropna().unique().tolist())
        sel_types = st.multiselect("Client Type", all_types, default=all_types)

        # Bonus controls
        all_loans = sorted(df["loan_applied"].dropna().unique().tolist())
        sel_loans = st.multiselect("Loan Applied", all_loans, default=all_loans)

        all_channels = sorted(df["referral_channel"].dropna().unique().tolist())
        sel_channels = st.multiselect("Referral Channel", all_channels, default=all_channels)

        age_min, age_max = int(df["age"].min()), int(df["age"].max())
        sel_age = st.slider("Buyer Age Range", min_value=age_min, max_value=age_max, value=(age_min, age_max))

        # Apply filters
        mask = (
            df["country"].isin(sel_countries)
            & df["acquisition_purpose"].isin(sel_purposes)
            & df["client_type"].isin(sel_types)
            & df["loan_applied"].isin(sel_loans)
            & df["referral_channel"].isin(sel_channels)
            & df["age"].between(sel_age[0], sel_age[1])
        )
        if sel_regions:
            mask &= df["region"].isin(sel_regions)

        fdf = df[mask].copy()

        st.markdown("---")
        render_html(
            f'<div style="background:rgba(20,184,166,0.14);border:1px solid rgba(45,212,191,0.35);border-radius:10px;padding:10px 12px;font-size:0.78rem;">'
            f'<div style="color:#99F6E4;font-weight:700;margin-bottom:3px;">ACTIVE SELECTION</div>'
            f'<div style="color:#FFFFFF;font-size:1.05rem;font-weight:800;">{len(fdf):,} / {len(df):,} Clients</div>'
            f'<div style="color:#CBD5E1;">Sil: {model_cfg["sil"]} &bull; ARI: {model_cfg["ari"]}</div>'
            f'</div>'
        )
        st.caption("Unified Mentor × Parcl Co. Limited  |  ML Capstone")

    # ---------------- HERO HEADER ----------------
    render_html(
        f'<div class="hero-banner">'
        f'<div class="hero-left">'
        f'{PARCL_LOGO_MAIN}'
        f'<div>'
        f'<div class="hero-eyebrow"><span class="pulse-dot"></span> Unified Mentor &times; Parcl Co. Limited</div>'
        f'<h1 class="hero-title">Buyer Segmentation &amp; Investment Intelligence</h1>'
        f'<p class="hero-sub">ML-driven clustering across 2,000 real estate buyers &amp; 7,305 property sales (2024–2025) &mdash; <strong>{model_label}</strong></p>'
        f'</div>'
        f'</div>'
        f'<div class="hero-badges">'
        f'<div class="hero-pill"><div class="hero-pill-val">{model_cfg["sil"]}</div><div class="hero-pill-lbl">Silhouette</div></div>'
        f'<div class="hero-pill"><div class="hero-pill-val">{model_cfg["ari"]}</div><div class="hero-pill-lbl">Ward ARI</div></div>'
        f'<div class="hero-pill"><div class="hero-pill-val">20 Towers</div><div class="hero-pill-lbl">Portfolio</div></div>'
        f'</div>'
        f'</div>'
    )

    if fdf.empty:
        st.warning("No clients match the current filter combination. Widen your sidebar filters to view insights.")
        st.stop()

    # ---------------- KPI ROW ----------------
    total_clients = len(fdf)
    client_share = total_clients / len(df) * 100
    total_rev = fdf["total_spend"].sum()
    avg_spend = fdf["total_spend"].mean()
    total_units = int(fdf["units_bought"].sum())
    avg_sat = fdf["satisfaction_score"].mean()
    intl_pct = fdf["is_international"].mean() * 100
    loan_pct = (fdf["loan_applied"] == "Yes").mean() * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(kpi_card_html(
            "Total Buyers", f"{total_clients:,}",
            f"{client_share:.1f}% of database &bull; {intl_pct:.1f}% Intl",
            "users", "#E0F2FE", "#0284C7",
        ))
    with k2:
        render_html(kpi_card_html(
            "Total Revenue", fmt_money(total_rev),
            f"{total_rev / df['total_spend'].sum() * 100:.1f}% of $2.52B sales",
            "dollar", "#CCFBF1", "#0D9488",
        ))
    with k3:
        render_html(kpi_card_html(
            "Avg Spend / Buyer", fmt_money(avg_spend),
            f"Avg price/unit: {fmt_money(fdf['avg_unit_price'].mean())}",
            "chart", "#FEF3C7", "#D97706",
        ))
    with k4:
        render_html(kpi_card_html(
            "Units Purchased", f"{total_units:,}",
            f"Avg {fdf['units_bought'].mean():.2f} units &bull; {fdf['office_ratio'].mean()*100:.1f}% Office",
            "building", "#EDE9FE", "#6D28D9",
        ))
    with k5:
        render_html(kpi_card_html(
            "Avg Satisfaction", f"{avg_sat:.2f} / 5",
            f"Loan-backed: {loan_pct:.1f}% of buyers",
            "star", "#FFE4E6", "#E11D48",
        ))

    st.write("")

    # ---------------- TABS ----------------
    tab_overview, tab_behavior, tab_geo, tab_insights, tab_explorer = st.tabs([
        "Overview & Personas",
        "Investor & Behavior",
        "Geographic Analysis",
        "Segment Insights & PRD",
        "Client Explorer & About",
    ])

    # =========================================================================
    # TAB 1: OVERVIEW & PERSONAS
    # =========================================================================
    with tab_overview:
        render_html(
            f'<div class="callout-card"><strong>Active Model ({model_cfg["tag"]}):</strong> {model_cfg["desc"]}</div>'
        )

        # Summary table for active segmentation
        seg_sum = (
            fdf.groupby(seg_col)
            .agg(
                clients=("client_id", "count"),
                revenue=("total_spend", "sum"),
                avg_spend=("total_spend", "mean"),
                avg_units=("units_bought", "mean"),
                avg_sat=("satisfaction_score", "mean"),
                intl_pct=("is_international", lambda s: s.mean() * 100),
                invest_pct=("purpose_enc", lambda s: s.mean() * 100),
                loan_pct=("loan_enc", lambda s: s.mean() * 100),
            )
            .reset_index()
            .sort_values("revenue", ascending=False)
        )
        seg_sum["client_pct"] = seg_sum["clients"] / len(fdf) * 100
        seg_sum["rev_m"] = seg_sum["revenue"] / 1e6

        c_left, c_right = st.columns([1.05, 1.25])
        with c_left:
            section_header("Client Distribution by Segment", "users", "#E0F2FE", "#0284C7")
            fig_donut = px.pie(
                seg_sum,
                names=seg_col,
                values="clients",
                hole=0.58,
                color=seg_col,
                color_discrete_map=ALL_COLORS,
            )
            fig_donut.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Clients: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            fig_donut.update_layout(
                annotations=[dict(
                    text=f"<b>{len(fdf):,}</b><br><span style='font-size:11px;color:#64748B'>Buyers</span>",
                    x=0.5, y=0.5, font_size=18, showarrow=False
                )]
            )
            fig_donut = style_fig(fig_donut, 370)
            fig_donut.update_layout(
                margin=dict(l=10, r=10, t=12, b=68),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.06,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=11),
                ),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with c_right:
            section_header("Total Revenue ($M) by Segment", "dollar", "#CCFBF1", "#0D9488")
            rev_sorted = seg_sum.sort_values("rev_m", ascending=True)
            fig_rev = px.bar(
                rev_sorted,
                x="rev_m",
                y=seg_col,
                orientation="h",
                color=seg_col,
                color_discrete_map=ALL_COLORS,
                text=rev_sorted.apply(lambda r: f"${r['rev_m']:.1f}M  ({int(r['clients'])} buyers)", axis=1),
            )
            fig_rev.update_traces(
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Revenue: $%{x:.2f}M<extra></extra>",
            )
            fig_rev.update_layout(
                showlegend=False,
                xaxis_title="Total Revenue ($ Millions)",
                yaxis_title="",
                xaxis=dict(range=[0, rev_sorted["rev_m"].max() * 1.32]),
            )
            st.plotly_chart(style_fig(fig_rev, 360), use_container_width=True)

        # Segment Persona Cards (with crisp inline SVG logos)
        section_header("Interactive Segment Persona Cards", "layers", "#EDE9FE", "#6D28D9")
        n_cols = 2 if len(seg_sum) in (2, 4) else 3
        rows_list = seg_sum.to_dict("records")
        for i in range(0, len(rows_list), n_cols):
            cols = st.columns(n_cols)
            for col_obj, r in zip(cols, rows_list[i:i + n_cols]):
                seg_name = r[seg_col]
                accent = ALL_COLORS.get(seg_name, "#0D9488")
                meta = SEGMENT_META.get(seg_name, {
                    "icon": "chart", "tag": "Segment",
                    "summary": "Cluster discovered by ML segmentation.",
                    "action": "Tailor outreach based on cluster spend and purpose metrics."
                })
                icon_svg = SVG_ICONS.get(meta["icon"], SVG_ICONS["chart"])
                with col_obj:
                    render_html(
                        f'<div class="seg-card" style="--accent:{accent};">'
                        f'<div class="seg-card-head">'
                        f'<div class="seg-icon-badge" style="background:{accent}1A;color:{accent};">{icon_svg}</div>'
                        f'<div>'
                        f'<div class="seg-tag" style="color:{accent};">{meta["tag"]}</div>'
                        f'<div class="seg-title">{seg_name}</div>'
                        f'</div>'
                        f'</div>'
                        f'<div class="seg-metrics">'
                        f'<span><b>{int(r["clients"]):,}</b> buyers ({r["client_pct"]:.1f}%)</span>'
                        f'<span><b>${r["rev_m"]:.1f}M</b> rev</span>'
                        f'<span>Avg <b>{fmt_money(r["avg_spend"])}</b></span>'
                        f'</div>'
                        f'<div class="seg-bar-bg"><div class="seg-bar-fill" style="width:{min(r["client_pct"], 100):.1f}%;background:{accent};"></div></div>'
                        f'<div class="seg-desc" style="margin-top:8px;">{meta["summary"]}</div>'
                        f'<div class="seg-action"><b>Recommended Action:</b> {meta["action"]}</div>'
                        f'</div>'
                    )

        # Segment Driver Grouped Bar Chart
        section_header("Core Behavioral Drivers Across Segments (%)", "trending", "#FEF3C7", "#D97706")
        drv_melt = seg_sum[[seg_col, "intl_pct", "invest_pct", "loan_pct"]].melt(
            id_vars=seg_col, var_name="Driver", value_name="Percentage"
        )
        drv_melt["Driver"] = drv_melt["Driver"].map({
            "intl_pct": "International Buyers %",
            "invest_pct": "Investment Purpose %",
            "loan_pct": "Loan Applied %",
        })
        fig_drv = px.bar(
            drv_melt,
            x=seg_col,
            y="Percentage",
            color="Driver",
            barmode="group",
            text_auto=".0f",
            color_discrete_map={
                "International Buyers %": "#EA580C",
                "Investment Purpose %": "#0D9488",
                "Loan Applied %": "#0284C7",
            },
        )
        fig_drv.update_traces(texttemplate="%{y:.0f}%", textposition="outside")
        fig_drv.update_layout(
            xaxis_title="",
            yaxis_title="Share of Segment (%)",
            yaxis=dict(range=[0, 118]),
        )
        st.plotly_chart(style_fig(fig_drv, 370), use_container_width=True)

    # =========================================================================
    # TAB 2: INVESTOR & BEHAVIOR ANALYTICS
    # =========================================================================
    with tab_behavior:
        col_pca, col_sun = st.columns([1.3, 1.0])

        with col_pca:
            if seg_col in ("segment_mm4", "segment_mm6") and "pca_mm_3" in fdf.columns:
                section_header("Interactive 3D PCA Cluster Space (66.0% Variance)", "globe", "#EDE9FE", "#6D28D9")
                fig_pca = px.scatter_3d(
                    fdf,
                    x="pca_mm_1",
                    y="pca_mm_2",
                    z="pca_mm_3",
                    color=seg_col,
                    color_discrete_map=ALL_COLORS,
                    hover_data=["client_id", "full_name", "country", "total_spend", "units_bought", "loan_applied"],
                    opacity=0.78,
                )
                fig_pca.update_traces(marker=dict(size=3.8))
                fig_pca.update_layout(
                    title=dict(text=""),
                    scene=dict(
                        xaxis_title="PC1: Loan (24.7%)",
                        yaxis_title="PC2: Purpose (22.5%)",
                        zaxis_title="PC3: Intl (18.8%)",
                    ),
                    height=430,
                    margin=dict(l=0, r=0, t=25, b=0),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.05, font=dict(size=10)),
                )
                st.plotly_chart(fig_pca, use_container_width=True)
            else:
                section_header("Interactive 2D PCA Behavioral Space (36.6% Variance)", "chart", "#EDE9FE", "#6D28D9")
                fig_pca = px.scatter(
                    fdf,
                    x="pca_std_1",
                    y="pca_std_2",
                    color=seg_col,
                    color_discrete_map=ALL_COLORS,
                    hover_data=["client_id", "full_name", "total_spend", "units_bought", "satisfaction_score", "office_ratio"],
                    opacity=0.75,
                )
                fig_pca.update_layout(xaxis_title="PC1 (20.3%)", yaxis_title="PC2 (16.3%)")
                st.plotly_chart(style_fig(fig_pca, 430), use_container_width=True)

        with col_sun:
            section_header("Purpose &times; Financing &times; Revenue Hierarchy", "landmark", "#CCFBF1", "#0D9488")
            sun_df = fdf.groupby([seg_col, "acquisition_purpose", "loan_applied"]).agg(
                revenue=("total_spend", "sum"), clients=("client_id", "count")
            ).reset_index()
            sun_df["loan_lbl"] = sun_df["loan_applied"].map({"Yes": "Loan-Backed", "No": "Self-Funded"})
            fig_sun = px.sunburst(
                sun_df,
                path=[seg_col, "acquisition_purpose", "loan_lbl"],
                values="revenue",
                color=seg_col,
                color_discrete_map=ALL_COLORS,
                hover_data=["clients"],
            )
            fig_sun.update_traces(
                hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.0f}<extra></extra>"
            )
            st.plotly_chart(style_fig(fig_sun, 430), use_container_width=True)

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            section_header("Total Spend Distribution by Segment", "dollar", "#E0F2FE", "#0284C7")
            fig_box = px.box(
                fdf,
                x=seg_col,
                y="total_spend",
                color=seg_col,
                color_discrete_map=ALL_COLORS,
                points="outliers",
            )
            fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Spend ($)")
            st.plotly_chart(style_fig(fig_box, 350), use_container_width=True)

        with c_b2:
            section_header("Acquisition Channel Revenue &amp; Buyer Count", "award", "#FEF3C7", "#D97706")
            ch_df = fdf.groupby(["referral_channel", seg_col]).agg(
                rev_m=("total_spend", lambda s: s.sum() / 1e6),
                clients=("client_id", "count"),
            ).reset_index()
            fig_ch = px.bar(
                ch_df,
                x="referral_channel",
                y="rev_m",
                color=seg_col,
                barmode="stack",
                color_discrete_map=ALL_COLORS,
                hover_data=["clients"],
            )
            fig_ch.update_layout(xaxis_title="Referral Channel", yaxis_title="Revenue ($ Millions)")
            st.plotly_chart(style_fig(fig_ch, 350), use_container_width=True)

        # Optional Portfolio & Tower Analytics (loaded dynamically if properties.csv is present)
        if props_df is not None:
            st.markdown("---")
            section_header("Portfolio Sales Timeline &amp; Unsold Inventory (from properties.csv)", "building", "#EDE9FE", "#6D28D9")
            sold_p = props_df[props_df["listing_status"] == "Sold"].copy()
            avail_p = props_df[props_df["listing_status"] == "Available"].copy()
            sold_filtered = sold_p[sold_p["client_ref"].isin(fdf["client_id"])]

            pt1, pt2, pt3 = st.columns(3)
            with pt1:
                render_html(kpi_card_html(
                    "Total Portfolio Units", f"{len(props_df):,}",
                    f"{len(sold_p):,} Sold &bull; {len(avail_p):,} Available",
                    "building", "#E0F2FE", "#0284C7",
                ))
            with pt2:
                render_html(kpi_card_html(
                    "Unsold Inventory Value", fmt_money(avail_p["sale_price"].sum()),
                    f"{(avail_p['unit_category']=='Apartment').sum():,} Apts &bull; {(avail_p['unit_category']=='Office').sum():,} Offices",
                    "trending", "#FEF3C7", "#D97706",
                ))
            with pt3:
                sell_through = len(sold_p) / len(props_df) * 100
                render_html(kpi_card_html(
                    "Sell-Through Rate", f"{sell_through:.1f}%",
                    f"Total value: {fmt_money(props_df['sale_price'].sum())}",
                    "shield", "#CCFBF1", "#0D9488",
                ))

            m_left, m_right = st.columns(2)
            with m_left:
                monthly = sold_filtered.groupby("year_month").agg(
                    rev_m=("sale_price", lambda s: s.sum() / 1e6),
                    units=("listing_id", "count"),
                ).reset_index()
                if not monthly.empty:
                    fig_m = px.area(
                        monthly, x="year_month", y="rev_m",
                        title="Monthly Sales Revenue ($M) — Filtered Buyers",
                        markers=True, hover_data=["units"],
                    )
                    fig_m.update_traces(line_color="#0D9488", fillcolor="rgba(13,148,136,0.16)")
                    fig_m.update_layout(xaxis_title="Month", yaxis_title="Revenue ($M)")
                    st.plotly_chart(style_fig(fig_m, 330), use_container_width=True)

            with m_right:
                tw = sold_filtered.groupby(["tower_number", "unit_category"]).agg(
                    rev_m=("sale_price", lambda s: s.sum() / 1e6)
                ).reset_index()
                if not tw.empty:
                    fig_tw = px.bar(
                        tw, x="tower_number", y="rev_m", color="unit_category",
                        title="Revenue ($M) by Tower & Unit Category",
                        color_discrete_map={"Apartment": "#0284C7", "Office": "#D97706"},
                        barmode="stack",
                    )
                    fig_tw.update_layout(xaxis_title="Tower # (1–20)", yaxis_title="Revenue ($M)", xaxis=dict(dtick=1))
                    st.plotly_chart(style_fig(fig_tw, 330), use_container_width=True)

    # =========================================================================
    # TAB 3: GEOGRAPHIC BUYER ANALYSIS
    # =========================================================================
    with tab_geo:
        g_left, g_right = st.columns([1.25, 1.0])

        with g_left:
            section_header("Global Buyer Footprint (10 Countries)", "globe", "#FFE4E6", "#EA580C")
            geo_c = fdf.groupby(["country", "country_iso"]).agg(
                clients=("client_id", "count"),
                rev_m=("total_spend", lambda s: round(s.sum() / 1e6, 2)),
                avg_spend=("total_spend", "mean"),
                top_seg=(seg_col, lambda s: s.value_counts().index[0]),
            ).reset_index()
            fig_world = px.choropleth(
                geo_c,
                locations="country_iso",
                color="clients",
                hover_name="country",
                hover_data={"country_iso": False, "clients": True, "rev_m": ":.2f", "top_seg": True},
                color_continuous_scale="Teal",
            )
            fig_world.update_geos(showframe=False, showcoastlines=True, projection_type="natural earth")
            fig_world.update_layout(coloraxis_colorbar_title="Buyers")
            st.plotly_chart(style_fig(fig_world, 400), use_container_width=True)

        with g_right:
            section_header("USA State-Level Demand (15 States)", "landmark", "#E0F2FE", "#0284C7")
            usa_df = fdf[fdf["country"] == "USA"].copy()
            if not usa_df.empty:
                usa_s = usa_df.groupby(["region", "state_code"]).agg(
                    clients=("client_id", "count"),
                    rev_m=("total_spend", lambda s: round(s.sum() / 1e6, 2)),
                ).reset_index()
                fig_usa = px.choropleth(
                    usa_s,
                    locations="state_code",
                    locationmode="USA-states",
                    scope="usa",
                    color="clients",
                    hover_name="region",
                    hover_data={"state_code": False, "clients": True, "rev_m": ":.2f"},
                    color_continuous_scale="Blues",
                )
                fig_usa.update_layout(coloraxis_colorbar_title="Buyers")
                st.plotly_chart(style_fig(fig_usa, 400), use_container_width=True)
            else:
                st.info("Filter includes only International buyers — select USA in the sidebar to view the US state map.")

        b_left, b_right = st.columns(2)
        with b_left:
            section_header("Top 12 Regions by Revenue ($M)", "chart", "#CCFBF1", "#0D9488")
            top_reg = fdf.groupby("region").agg(
                clients=("client_id", "count"),
                rev_m=("total_spend", lambda s: s.sum() / 1e6),
            ).sort_values("rev_m", ascending=False).head(12).sort_values("rev_m", ascending=True).reset_index()
            fig_reg = px.bar(
                top_reg, x="rev_m", y="region", orientation="h",
                color="rev_m", color_continuous_scale="Tealgrn",
                text=top_reg.apply(lambda r: f"${r['rev_m']:.1f}M ({int(r['clients'])})", axis=1),
            )
            fig_reg.update_traces(textposition="outside")
            fig_reg.update_layout(
                coloraxis_showscale=False, yaxis_title="",
                xaxis_title="Revenue ($ Millions)",
                xaxis=dict(range=[0, top_reg["rev_m"].max() * 1.3]),
            )
            st.plotly_chart(style_fig(fig_reg, 380), use_container_width=True)

        with b_right:
            section_header("Country &times; Segment Buyer Matrix", "layers", "#EDE9FE", "#6D28D9")
            heat = pd.crosstab(fdf["country"], fdf[seg_col])
            fig_heat = px.imshow(
                heat,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="YlGnBu",
            )
            fig_heat.update_layout(xaxis_title="", yaxis_title="")
            st.plotly_chart(style_fig(fig_heat, 380), use_container_width=True)

    # =========================================================================
    # TAB 4: SEGMENT INSIGHTS & PRD COMPARISON
    # =========================================================================
    with tab_insights:
        section_header("Descriptive Statistics per Active Segment", "chart", "#E0F2FE", "#0284C7")
        desc_tbl = fdf.groupby(seg_col).agg(
            Clients=("client_id", "count"),
            Share_Pct=("client_id", lambda s: round(len(s) / len(fdf) * 100, 2)),
            Revenue_M=("total_spend", lambda s: round(s.sum() / 1e6, 2)),
            Avg_Spend=("total_spend", lambda s: round(s.mean(), 0)),
            Median_Spend=("total_spend", lambda s: round(s.median(), 0)),
            Avg_Units=("units_bought", lambda s: round(s.mean(), 2)),
            Avg_Unit_Price=("avg_unit_price", lambda s: round(s.mean(), 0)),
            Avg_Age=("age", lambda s: round(s.mean(), 1)),
            Avg_Sat=("satisfaction_score", lambda s: round(s.mean(), 2)),
            Office_Pct=("office_ratio", lambda s: round(s.mean() * 100, 1)),
            Intl_Pct=("is_international", lambda s: round(s.mean() * 100, 1)),
            Company_Pct=("client_type_enc", lambda s: round(s.mean() * 100, 1)),
            Invest_Pct=("purpose_enc", lambda s: round(s.mean() * 100, 1)),
            Loan_Pct=("loan_enc", lambda s: round(s.mean() * 100, 1)),
            Top_Country=("country", lambda s: s.value_counts().index[0]),
            Top_Channel=("referral_channel", lambda s: s.value_counts().index[0]),
        ).reset_index()
        st.dataframe(
            desc_tbl.style.format({
                "Share_Pct": "{:.2f}%",
                "Revenue_M": "${:,.2f}M",
                "Avg_Spend": "${:,.0f}",
                "Median_Spend": "${:,.0f}",
                "Avg_Unit_Price": "${:,.0f}",
                "Office_Pct": "{:.1f}%",
                "Intl_Pct": "{:.1f}%",
                "Company_Pct": "{:.1f}%",
                "Invest_Pct": "{:.1f}%",
                "Loan_Pct": "{:.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        c_prd1, c_prd2 = st.columns([1.25, 1.0])
        with c_prd1:
            section_header("PRD Hypothesis vs ML-Discovered Truth", "shield", "#CCFBF1", "#0D9488")
            prd_compare = pd.DataFrame([
                {
                    "PRD Hypothesis": "C1: Global Investors",
                    "What ML Actually Found": "International Buyers (462 clients, $567.7M) cleanly isolated at 100% non-USA (UK, Canada, Germany...).",
                    "Status": "Confirmed",
                },
                {
                    "PRD Hypothesis": "C2: First-Time / Loan Buyers",
                    "What ML Actually Found": "Domestic Loan-Backed Home (387 clients, 100% loan) & Self-Funded Home (681 clients, $874.0M).",
                    "Status": "Refined",
                },
                {
                    "PRD Hypothesis": "C3: Corporate Buyers",
                    "What ML Actually Found": "103 Companies (5.15%) match Individual spending ($1.26M vs $1.26M, 3.70 vs 3.65 units) — spread evenly (4.7%–5.7%) across all clusters!",
                    "Status": "Important Finding",
                },
                {
                    "PRD Hypothesis": "C4: Luxury / High-Value Investors",
                    "What ML Actually Found": "StdScaler exposes 51 High-Volume Bulk Buyers (C0001–C0200, avg 7.29 units, $2.40M) & 555 Premium/Office-Tilt buyers ($409.9K/unit).",
                    "Status": "Discovered",
                },
            ])
            st.dataframe(prd_compare, use_container_width=True, hide_index=True)

        with c_prd2:
            section_header("Validated Clustering Benchmarks (Full n=2,000)", "award", "#FEF3C7", "#D97706")
            bench = pd.DataFrame([
                {"Scaler + k": "MinMax k=4", "KMeans Sil": 0.2967, "Ward HC Sil": 0.2778, "ARI": 0.8980},
                {"Scaler + k": "MinMax k=5", "KMeans Sil": 0.3443, "Ward HC Sil": 0.3005, "ARI": 0.7603},
                {"Scaler + k": "MinMax k=6", "KMeans Sil": 0.3711, "Ward HC Sil": 0.3356, "ARI": 0.8679},
                {"Scaler + k": "Standard k=4", "KMeans Sil": 0.1279, "Ward HC Sil": 0.0866, "ARI": 0.1893},
                {"Scaler + k": "Standard k=5", "KMeans Sil": 0.1281, "Ward HC Sil": 0.0863, "ARI": 0.2279},
                {"Scaler + k": "Standard k=6", "KMeans Sil": 0.1252, "Ward HC Sil": 0.0731, "ARI": 0.2588},
            ])
            st.dataframe(bench, use_container_width=True, hide_index=True)
            render_html(
                '<div class="callout-card" style="margin-top:10px;border-left-color:#D97706;">'
                '<strong>Key Methodological Takeaway:</strong> PCA confirms MinMax clustering is cleanly driven by '
                '<strong>PC1 Loan (0.98)</strong>, <strong>PC2 Purpose (0.98)</strong>, and <strong>PC3 International (1.00)</strong> '
                '(66.0% combined variance). StandardScaler complements it by surfacing volume, office-ratio, and satisfaction extremes.'
                '</div>'
            )

    # =========================================================================
    # TAB 5: CLIENT EXPLORER & ABOUT DATASET
    # =========================================================================
    with tab_explorer:
        ex_left, ex_right = st.columns([1.0, 1.35])
        with ex_left:
            section_header("Single-Client Spotlight", "users", "#E0F2FE", "#0284C7")
            sel_cid = st.selectbox("Inspect any Buyer ID", fdf["client_id"].tolist(), index=0)
            row = fdf[fdf["client_id"] == sel_cid].iloc[0]
            seg_lbl = row[seg_col]
            accent = ALL_COLORS.get(seg_lbl, "#0D9488")
            icon_key = SEGMENT_META.get(seg_lbl, {"icon": "users"})["icon"]
            render_html(
                f'<div class="spotlight-card">'
                f'<div style="display:flex;align-items:center;gap:14px;">'
                f'<div style="width:48px;height:48px;border-radius:12px;background:{accent};display:flex;align-items:center;justify-content:center;color:#FFFFFF;">{SVG_ICONS[icon_key]}</div>'
                f'<div>'
                f'<div style="font-size:0.72rem;color:#94A3B8;letter-spacing:0.05em;text-transform:uppercase;">{row["client_id"]} &bull; {row["client_type"]}</div>'
                f'<div style="font-size:1.22rem;font-weight:800;color:#FFFFFF;">{row["full_name"]}</div>'
                f'<div style="display:inline-block;margin-top:4px;background:{accent}33;border:1px solid {accent};color:#F8FAFC;font-size:0.72rem;font-weight:600;padding:2px 9px;border-radius:999px;">{seg_lbl}</div>'
                f'</div>'
                f'</div>'
                f'<div class="spotlight-grid">'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Total Spend</div><div class="spot-stat-val">{fmt_money(row["total_spend"])}</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Units / Towers</div><div class="spot-stat-val">{int(row["units_bought"])} / {int(row["unique_towers"])}</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Location</div><div class="spot-stat-val">{row["region"]}, {row["country"]}</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Age / Gender</div><div class="spot-stat-val">{int(row["age"])} / {row["gender"]}</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Purpose / Loan</div><div class="spot-stat-val">{row["acquisition_purpose"]} / {row["loan_applied"]}</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Satisfaction</div><div class="spot-stat-val">{int(row["satisfaction_score"])} / 5</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Office Ratio</div><div class="spot-stat-val">{row["office_ratio"]*100:.0f}%</div></div>'
                f'<div class="spot-stat"><div class="spot-stat-lbl">Channel</div><div class="spot-stat-val">{row["referral_channel"]}</div></div>'
                f'</div>'
                f'</div>'
            )

        with ex_right:
            section_header("About This Project &amp; Dataset Guide", "building", "#CCFBF1", "#0D9488")
            render_html(
                '<div class="callout-card">'
                '<strong>Project:</strong> Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence (<strong>Unified Mentor &times; Parcl Co. Limited</strong>).<br><br>'
                '<strong>What is inside the dataset?</strong><br>'
                '&bull; <b><code>clients.csv</code> (2,000 rows, 12 cols):</b> Buyer demographics (age 24–94, gender), entity type (1,897 Individuals / 103 Companies), 10 countries (1,538 USA + 462 International across 57 regions), acquisition purpose (1,385 Home / 615 Investment), loan status, referral channel, and satisfaction score (1–5).<br>'
                '&bull; <b><code>properties.csv</code> (10,000 rows, 9 cols):</b> Real estate portfolio across 20 towers (Jan 2024 – Dec 2025): <b>7,305 Sold units ($2.52B)</b> and <b>2,695 Available units ($923.0M)</b> spanning Apartments (8,547) and Offices (1,453).<br>'
                '&bull; <b><code>buyer_segmentation_final.csv</code> (2,000 rows):</b> Merged, cleaned, encoded, and clustered master dataset powering this live dashboard.'
                '</div>'
            )

        st.markdown("---")
        section_header("Filtered Buyer Directory &amp; CSV Export", "layers", "#EDE9FE", "#6D28D9")
        search_q = st.text_input("Search by Client ID, Name, Country, or Region", "")
        tbl_df = fdf.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            tbl_df = tbl_df[
                tbl_df["client_id"].str.lower().str.contains(q, na=False)
                | tbl_df["full_name"].str.lower().str.contains(q, na=False)
                | tbl_df["country"].str.lower().str.contains(q, na=False)
                | tbl_df["region"].str.lower().str.contains(q, na=False)
            ]

        show_cols = [
            "client_id", "full_name", "client_type", seg_col, "country", "region",
            "age", "acquisition_purpose", "loan_applied", "referral_channel",
            "satisfaction_score", "units_bought", "total_spend", "avg_unit_price", "office_ratio",
        ]
        st.dataframe(tbl_df[show_cols], use_container_width=True, height=340, hide_index=True)

        csv_bytes = tbl_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"Download Filtered Buyers CSV ({len(tbl_df):,} rows)",
            data=csv_bytes,
            file_name="parcl_filtered_buyers.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
