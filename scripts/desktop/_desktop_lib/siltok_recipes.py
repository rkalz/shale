"""Static pretraining and cooldown `.siltok` shard mix recipes."""

from __future__ import annotations

from typing import Dict

# Strictly fresh unseen byte slices across domains 01-22:
#   Code+SE:   1.45 GB (~22.6%)  [hard >=10% floor easily cleared]
#   Math+STEM: 1.60 GB (~24.9%)
#   Core Web/OER/Wiki/Papers/Books/Everyday: 3.00 GB (~46.7%)
#   New domains 13-22: ~0.40+ GB (~5.8-6.5%)
PLATEAU_MIX_GB: Dict[str, float] = {
    "02_code.txt": 0.70,
    "12_js_ts_clean.txt": 0.25,
    "03_stackexchange.txt": 0.50,
    "10_math_high_density.txt": 0.95,
    "04_math_stem.txt": 0.65,
    "01_web_edu.txt": 0.95,
    "05_textbooks_oer.txt": 0.60,
    "06_wikipedia_2026.txt": 0.40,
    "07_papers.txt": 0.40,
    "09_everyday_howto.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.40,
    "08_books.txt": 0.15,
    "13_llm_research.txt": 0.06,
    "14_earth_space_science.txt": 0.31,
    "15_humanities_phil_religion.txt": 0.091,
    "16_systems_hw_net_crypto.txt": 0.070,
    "22_law_governance_urban.txt": 0.180,
    "25_sports.txt": 0.060,
}

PLATEAU_START_FRAC: Dict[str, float] = {
    "02_code.txt": 0.30,
    "12_js_ts_clean.txt": 0.35,
    "03_stackexchange.txt": 0.35,
    "10_math_high_density.txt": 0.45,
    "04_math_stem.txt": 0.42,
    "01_web_edu.txt": 0.40,
    "05_textbooks_oer.txt": 0.38,
    "06_wikipedia_2026.txt": 0.52,
    "07_papers.txt": 0.38,
    "09_everyday_howto.txt": 0.62,
    "11_commonsense_science_howto.txt": 0.45,
    "08_books.txt": 0.40,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "25_sports.txt": 0.0,
}

NEXT_PLATEAU_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.95,
    "02_code.txt": 0.90,
    "03_stackexchange.txt": 0.55,
    "04_math_stem.txt": 0.38,
    "05_textbooks_oer.txt": 0.50,
    "06_wikipedia_2026.txt": 0.40,
    "07_papers.txt": 0.32,
    "08_books.txt": 0.11,
    "09_everyday_howto.txt": 0.45,
    "10_math_high_density.txt": 0.85,
    "11_commonsense_science_howto.txt": 0.35,
    "12_js_ts_clean.txt": 0.25,
    "13_llm_research.txt": 0.06,
    "14_earth_space_science.txt": 0.26,
    "15_humanities_phil_religion.txt": 0.04,
    "16_systems_hw_net_crypto.txt": 0.07,
    "22_law_governance_urban.txt": 0.10,
    "23_medicine_biomed.txt": 0.15,
    "24_econ_finance_stem.txt": 0.16,
    "25_sports.txt": 0.02,
}

NEXT_PLATEAU_START_FRAC: Dict[str, float] = {
    "01_web_edu.txt": 0.56,
    "02_code.txt": 0.46,
    "03_stackexchange.txt": 0.53,
    "04_math_stem.txt": 0.84,
    "05_textbooks_oer.txt": 0.65,
    "06_wikipedia_2026.txt": 0.73,
    "07_papers.txt": 0.58,
    "08_books.txt": 0.74,
    "09_everyday_howto.txt": 0.79,
    "10_math_high_density.txt": 0.0,
    "11_commonsense_science_howto.txt": 0.0,
    "12_js_ts_clean.txt": 0.0,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "23_medicine_biomed.txt": 0.0,
    "24_econ_finance_stem.txt": 0.0,
    "25_sports.txt": 0.0,
}

ANNEAL_MIX_GB: Dict[str, float] = {
    "05_textbooks_oer.txt": 0.45,
    "06_wikipedia_2026.txt": 0.35,
    "10_math_high_density.txt": 0.50,
    "04_math_stem.txt": 0.25,
    "01_web_edu.txt": 0.35,
    "11_commonsense_science_howto.txt": 0.20,
    "02_code.txt": 0.35,
    "12_js_ts_clean.txt": 0.12,
    "07_papers.txt": 0.15,
    "03_stackexchange.txt": 0.22,
    "13_llm_research.txt": 0.04,
    "14_earth_space_science.txt": 0.16,
    "15_humanities_phil_religion.txt": 0.108,
    "16_systems_hw_net_crypto.txt": 0.070,
    "22_law_governance_urban.txt": 0.26,
    "23_medicine_biomed.txt": 0.10,
    "24_econ_finance_stem.txt": 0.10,
    "25_sports.txt": 0.08,
}

ANNEAL_START_FRAC: Dict[str, float] = {
    k: (0.0 if (k[:2].isdigit() and int(k[:2]) >= 13) else 0.74)
    for k in ANNEAL_MIX_GB
}

NEXT_ANNEAL_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.35,
    "02_code.txt": 0.35,
    "03_stackexchange.txt": 0.22,
    "04_math_stem.txt": 0.25,
    "05_textbooks_oer.txt": 0.45,
    "06_wikipedia_2026.txt": 0.35,
    "07_papers.txt": 0.15,
    "08_books.txt": 0.08,
    "09_everyday_howto.txt": 0.18,
    "10_math_high_density.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.20,
    "12_js_ts_clean.txt": 0.12,
    "13_llm_research.txt": 0.04,
    "14_earth_space_science.txt": 0.16,
    "15_humanities_phil_religion.txt": 0.06,
    "16_systems_hw_net_crypto.txt": 0.07,
    "22_law_governance_urban.txt": 0.16,
    "23_medicine_biomed.txt": 0.12,
    "24_econ_finance_stem.txt": 0.12,
    "25_sports.txt": 0.06,
}

NEXT_ANNEAL_START_FRAC: Dict[str, float] = {
    k: (0.0 if (k[:2].isdigit() and int(k[:2]) >= 13) else 0.78)
    for k in NEXT_ANNEAL_MIX_GB
}

# Knowledge + reasoning tilted, forum-scrubbed mix (~6.8 GB raw -> ~1.9B tokens).
CLEAN_PLATEAU_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.90,
    "02_code.txt": 0.90,
    "03_stackexchange.txt": 0.38,
    "04_math_stem.txt": 0.65,
    "05_textbooks_oer.txt": 0.75,
    "06_wikipedia_2026.txt": 0.65,
    "07_papers.txt": 0.45,
    "08_books.txt": 0.15,
    "09_everyday_howto.txt": 0.35,
    "10_math_high_density.txt": 0.85,
    "11_commonsense_science_howto.txt": 0.28,
    "12_js_ts_clean.txt": 0.25,
    "13_llm_research.txt": 0.057,
    "14_earth_space_science.txt": 0.252,
    "15_humanities_phil_religion.txt": 0.035,
    "16_systems_hw_net_crypto.txt": 0.067,
    "22_law_governance_urban.txt": 0.090,
    "23_medicine_biomed.txt": 0.146,
    "24_econ_finance_stem.txt": 0.157,
    "25_sports.txt": 0.014,
}

CLEAN_PLATEAU_START_FRAC: Dict[str, float] = {
    "01_web_edu.txt": 0.84,
    "02_code.txt": 0.66,
    "03_stackexchange.txt": 0.86,
    "04_math_stem.txt": 0.15,
    "05_textbooks_oer.txt": 0.05,
    "06_wikipedia_2026.txt": 0.10,
    "07_papers.txt": 0.74,
    "08_books.txt": 0.05,
    "09_everyday_howto.txt": 0.25,
    "10_math_high_density.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.55,
    "12_js_ts_clean.txt": 0.35,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "23_medicine_biomed.txt": 0.0,
    "24_econ_finance_stem.txt": 0.0,
    "25_sports.txt": 0.0,
}

# High-density long-context cooldown mix (~2.8 GB raw + 7% SFT v9 replay, forum-scrubbed).
CLEAN_ANNEAL_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.25,
    "02_code.txt": 0.30,
    "03_stackexchange.txt": 0.10,
    "04_math_stem.txt": 0.22,
    "05_textbooks_oer.txt": 0.35,
    "06_wikipedia_2026.txt": 0.30,
    "07_papers.txt": 0.22,
    "08_books.txt": 0.10,
    "09_everyday_howto.txt": 0.10,
    "10_math_high_density.txt": 0.30,
    "11_commonsense_science_howto.txt": 0.10,
    "12_js_ts_clean.txt": 0.08,
    "13_llm_research.txt": 0.03,
    "14_earth_space_science.txt": 0.08,
    "15_humanities_phil_religion.txt": 0.02,
    "16_systems_hw_net_crypto.txt": 0.03,
    "22_law_governance_urban.txt": 0.04,
    "23_medicine_biomed.txt": 0.06,
    "24_econ_finance_stem.txt": 0.06,
    "25_sports.txt": 0.01,
}

CLEAN_ANNEAL_START_FRAC: Dict[str, float] = {
    "01_web_edu.txt": 0.76,
    "02_code.txt": 0.87,
    "03_stackexchange.txt": 0.78,
    "04_math_stem.txt": 0.55,
    "05_textbooks_oer.txt": 0.82,
    "06_wikipedia_2026.txt": 0.82,
    "07_papers.txt": 0.45,
    "08_books.txt": 0.45,
    "09_everyday_howto.txt": 0.50,
    "10_math_high_density.txt": 0.25,
    "11_commonsense_science_howto.txt": 0.30,
    "12_js_ts_clean.txt": 0.10,
    "13_llm_research.txt": 0.45,
    "14_earth_space_science.txt": 0.50,
    "15_humanities_phil_religion.txt": 0.40,
    "16_systems_hw_net_crypto.txt": 0.45,
    "22_law_governance_urban.txt": 0.50,
    "23_medicine_biomed.txt": 0.50,
    "24_econ_finance_stem.txt": 0.50,
    "25_sports.txt": 0.30,
}
