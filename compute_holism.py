#!/usr/bin/env python3
"""
Holism/interdependence experiment: document the actual correlation-induction method,
compute achieved correlations, and check MENA data correlations.
"""

import numpy as np
import pandas as pd
from scipy import stats
import random
from typing import List, Dict, Tuple

SEED = 42

# ============================================================================
# Reproduction of Cell 54: generate_personas_with_dependencies
# ============================================================================

def generate_categorical_distribution_i(factor, num_categories, dominant_index=0):
    if factor <= 0.1:
        probs = [0.95 if i == dominant_index else 0.05 / (num_categories - 1) for i in range(num_categories)]
    elif factor >= 0.9:
        probs = [1 / num_categories] * num_categories
    else:
        dominant_prob = 0.7
        remaining_prob = (1 - dominant_prob) / (num_categories - 1)
        probs = [dominant_prob if i == dominant_index else remaining_prob for i in range(num_categories)]
    return probs

def generate_numerical_distribution_i(factor, min_val, max_val, is_income=False):
    range_width = max_val - min_val
    if is_income:
        mean = np.log((min_val + max_val) / 2)
        if factor <= 0.1:
            std_dev = 0.01
        elif factor >= 0.9:
            std_dev = 0.4
        else:
            std_dev = 0.1
    else:
        mean = (min_val + max_val) / 2
        if factor <= 0.1:
            std_dev = range_width * 0.01
        elif factor >= 0.9:
            std_dev = range_width * 0.4
        else:
            std_dev = range_width * 0.15
    return mean, std_dev

def generate_likert_distribution_i(factor):
    if factor <= 0.1:
        return [0.85, 0.1, 0.05, 0, 0]
    elif factor >= 0.9:
        return [1 / 5] * 5
    else:
        return [0.3, 0.25, 0.2, 0.15, 0.1]

def generate_personas_with_dependencies(num_personas, seed=42,
                                        categorical_diversity='medium',
                                        numerical_diversity='medium',
                                        likert_diversity='medium'):
    np.random.seed(seed)
    random.seed(seed)

    genders = ['Male', 'Female']
    occupations = ['Student', 'Engineer', 'Teacher', 'Artist', 'Manager', 'Entrepreneur']
    age_range = (18, 80)
    income_range = (20000, 150000)
    tech_savviness_scale = [1, 2, 3, 4, 5]

    def get_diversity_factor(level):
        if level.lower() == 'low':   return 0.1
        elif level.lower() == 'high': return 0.9
        else:                         return 0.5

    categorical_factor = get_diversity_factor(categorical_diversity)
    numerical_factor   = get_diversity_factor(numerical_diversity)
    likert_factor      = get_diversity_factor(likert_diversity)

    gender_probs = generate_categorical_distribution_i(categorical_factor, len(genders))
    personas = []

    for _ in range(num_personas):
        persona = {}

        # Gender
        persona['gender'] = np.random.choice(genders, p=gender_probs)

        # Age
        age_mean, age_std = generate_numerical_distribution_i(numerical_factor, *age_range)
        age = int(np.random.normal(age_mean, age_std))
        age = max(age_range[0], min(age, age_range[1]))
        persona['age'] = age

        # Occupation (depends on gender)
        if persona['gender'] == 'Male':
            dominant_occupation_index = 1  # Engineer dominant for males
        else:
            dominant_occupation_index = 2  # Teacher dominant for females
        occ_probs = generate_categorical_distribution_i(
            categorical_factor, len(occupations), dominant_index=dominant_occupation_index)
        persona['occupation'] = np.random.choice(occupations, p=occ_probs)

        # Income (depends on age and occupation)
        base_income = ((age - age_range[0]) / (age_range[1] - age_range[0])) \
                      * (income_range[1] - income_range[0]) + income_range[0]
        occupation_income_multiplier = {
            'Student': 0.5, 'Engineer': 1.2, 'Teacher': 0.8,
            'Artist': 0.7, 'Manager': 1.5, 'Entrepreneur': 1.8
        }
        income_mean = base_income * occupation_income_multiplier[persona['occupation']]
        income_mean = max(income_range[0], min(income_mean, income_range[1]))
        income_std_dev = income_mean * numerical_factor * 0.1
        income = int(np.random.normal(income_mean, income_std_dev))
        income = max(income_range[0], min(income, income_range[1]))
        persona['annual_income'] = income

        # Tech savviness (nominally age-dependent, but same distribution for all age bands)
        likert_probs = generate_likert_distribution_i(likert_factor)
        persona['tech_savviness'] = np.random.choice(tech_savviness_scale, p=likert_probs)

        personas.append(persona)

    return personas


# ============================================================================
# Reproduction of generate_personas_with_feedback (uncorrelated baseline)
# from cells 15-22 of the notebook
# ============================================================================

def generate_categorical_distribution(factor, num_categories):
    if factor <= 0.1:
        probs = [0.9] + [(0.1 / (num_categories - 1))] * (num_categories - 1)
    elif factor >= 0.9:
        probs = [1/num_categories] * num_categories
    else:
        dominant_prob = 0.7
        remaining_prob = (1 - dominant_prob) / (num_categories - 1)
        probs = [dominant_prob] + [remaining_prob] * (num_categories - 1)
    return probs

def generate_numerical_distribution(factor, min_val, max_val, is_income=False):
    range_width = max_val - min_val
    if is_income:
        mean = np.log((min_val + max_val) / 2)
        std_dev = {True: 0.01, False: 0.4}.get(factor <= 0.1, 0.1)
        if factor <= 0.1: std_dev = 0.01
        elif factor >= 0.9: std_dev = 0.4
        else: std_dev = 0.1
        skew = 0.5
    else:
        mean = (min_val + max_val) / 2
        if factor <= 0.1: std_dev = range_width * 0.01
        elif factor >= 0.9: std_dev = range_width * 0.4
        else: std_dev = range_width * 0.15
        skew = 0
    return mean, std_dev, skew

def generate_likert_distribution(factor):
    if factor <= 0.1:   return [0.7, 0.2, 0.1, 0, 0]
    elif factor >= 0.9: return [0.2, 0.2, 0.2, 0.2, 0.2]
    else:               return [0.3, 0.25, 0.2, 0.15, 0.1]

def generate_personas_with_feedback(num_personas, seed=42,
                                    categorical_diversity='medium',
                                    numerical_diversity='medium',
                                    likert_diversity='medium',
                                    max_attempts=10):
    np.random.seed(seed)
    random.seed(seed)

    genders = ['Male', 'Female', 'Non-binary']
    occupations = ['Student', 'Engineer', 'Teacher', 'Artist', 'Manager', 'Entrepreneur']
    age_range = (18, 80)
    income_range = (20000, 150000)
    tech_scale = [1, 2, 3, 4, 5]

    def get_factor(level):
        if level.lower() == 'low':   return 0.1
        elif level.lower() == 'high': return 0.9
        else:                         return 0.5

    cf = get_factor(categorical_diversity)
    nf = get_factor(numerical_diversity)
    lf = get_factor(likert_diversity)

    gender_probs = generate_categorical_distribution(cf, len(genders))
    occ_probs    = generate_categorical_distribution(cf, len(occupations))
    tech_probs   = generate_likert_distribution(lf)
    age_mean, age_std, _ = generate_numerical_distribution(nf, *age_range)
    inc_mean, inc_std, _ = generate_numerical_distribution(nf, *income_range, is_income=True)

    personas = []
    for _ in range(num_personas):
        p = {}
        p['gender']        = np.random.choice(genders, p=gender_probs)
        p['occupation']    = np.random.choice(occupations, p=occ_probs)
        p['tech_savviness']= np.random.choice(tech_scale, p=tech_probs)
        age = int(np.clip(np.random.normal(age_mean, age_std), *age_range))
        p['age'] = age
        raw_inc = int(np.exp(np.random.normal(inc_mean, inc_std)))
        p['annual_income'] = int(np.clip(raw_inc, *income_range))
        personas.append(p)

    return personas, {}


# ============================================================================
# Step 3: compute achieved correlations
# ============================================================================

OCC_ORDER = ['Student', 'Engineer', 'Teacher', 'Artist', 'Manager', 'Entrepreneur']
OCC_NUM   = {o: i for i, o in enumerate(OCC_ORDER)}

def personas_to_df(personas):
    rows = []
    for p in personas:
        rows.append({
            'age':           p['age'],
            'annual_income': p['annual_income'],
            'tech_savviness':p['tech_savviness'],
            'occupation_num': OCC_NUM.get(p.get('occupation', 'Student'), 0),
            'gender_num':    0 if p.get('gender', 'Male') == 'Male' else 1,
        })
    return pd.DataFrame(rows)


def compute_correlations(df, label):
    pairs = [
        ('age', 'annual_income'),
        ('age', 'tech_savviness'),
        ('annual_income', 'occupation_num'),
    ]
    results = []
    for a, b in pairs:
        pearson_r, pearson_p = stats.pearsonr(df[a], df[b])
        spearman_r, spearman_p = stats.spearmanr(df[a], df[b])
        results.append({
            'condition': label,
            'pair': f'{a} vs {b}',
            'pearson_r': round(pearson_r, 2),
            'pearson_p': round(pearson_p, 4),
            'spearman_rho': round(spearman_r, 2),
            'spearman_p': round(spearman_p, 4),
        })
    return results


N_PERSONAS = 50
N_SETS     = 10
DIV        = 'medium'

all_corr = []

# Correlated sets
print("Generating correlated persona sets ...")
for i in range(N_SETS):
    personas = generate_personas_with_dependencies(N_PERSONAS, seed=SEED + i,
                                                   categorical_diversity=DIV,
                                                   numerical_diversity=DIV,
                                                   likert_diversity=DIV)
    df = personas_to_df(personas)
    all_corr.extend(compute_correlations(df, 'correlated'))

# Uncorrelated sets
print("Generating uncorrelated persona sets ...")
for i in range(N_SETS):
    personas, _ = generate_personas_with_feedback(N_PERSONAS, seed=SEED + i,
                                                  categorical_diversity=DIV,
                                                  numerical_diversity=DIV,
                                                  likert_diversity=DIV)
    df = personas_to_df(personas)
    all_corr.extend(compute_correlations(df, 'uncorrelated'))

corr_df = pd.DataFrame(all_corr)

# Average across sets
summary = corr_df.groupby(['condition', 'pair']).agg(
    mean_pearson_r=('pearson_r', 'mean'),
    mean_spearman_rho=('spearman_rho', 'mean')
).reset_index()
summary['mean_pearson_r']    = summary['mean_pearson_r'].round(2)
summary['mean_spearman_rho'] = summary['mean_spearman_rho'].round(2)

print("\n=== STEP 3: Achieved correlations (averaged over 10 sets of 50 personas) ===")
print(summary.to_string(index=False))


# ============================================================================
# Step 4: MENA real-world correlations
# ============================================================================

print("\n=== STEP 4: MENA real-world dataset correlations ===")

excel_file = '/home/user/psdm/Real World Persona Set Evaluation/MENA Personas.xlsx'

LIKERT_MAP = {
    "Strongly Disagree": 1, "Disagree": 2,
    "Neither Disagree Nor Agree": 3,
    "Agree": 4, "Strongly Agree": 5
}
AGE_MAP = {'18-24': 21, '25-34': 29.5, '35-44': 39.5,
           '45-54': 49.5, '55-64': 59.5, '65+': 70}

all_mena_rows = []

for sheet in ['Low Diversity', 'Medium Diversity', 'High Diversity']:
    df_raw = pd.read_excel(excel_file, sheet_name=sheet)
    persona_cols = [c for c in df_raw.columns if 'Persona' in c]

    for col in persona_cols:
        row_dict = dict(zip(df_raw['survey_item'].str.strip(), df_raw[col]))
        rec = {}

        # Age
        age_raw = row_dict.get('Age', None)
        rec['age'] = AGE_MAP.get(age_raw, np.nan)

        # Hours on internet → proxy for tech-savviness
        for key in row_dict:
            if 'internet' in key.lower() and 'hours' in key.lower():
                val = row_dict[key]
                try:
                    rec['hours_internet'] = float(val)
                except:
                    rec['hours_internet'] = np.nan
                break

        # Likert items (average as proxy)
        likert_vals = []
        for key, val in row_dict.items():
            if isinstance(val, str) and val in LIKERT_MAP:
                likert_vals.append(LIKERT_MAP[val])
        rec['avg_likert'] = np.mean(likert_vals) if likert_vals else np.nan

        # Gender
        gender_raw = str(row_dict.get('Gender', '')).strip().lower()
        rec['gender_num'] = 0 if gender_raw == 'male' else 1

        all_mena_rows.append(rec)

mena_df = pd.DataFrame(all_mena_rows).dropna(subset=['age', 'hours_internet'])
print(f"MENA usable rows: {len(mena_df)}")
print(mena_df[['age', 'hours_internet', 'avg_likert']].to_string(index=False))

if len(mena_df) >= 3:
    pr, pp = stats.pearsonr(mena_df['age'], mena_df['hours_internet'])
    sr, sp = stats.spearmanr(mena_df['age'], mena_df['hours_internet'])
    print(f"\nMENA  age vs hours_internet  (proxy for tech-savviness):")
    print(f"  Pearson r = {pr:.2f} (p={pp:.4f}),  Spearman rho = {sr:.2f} (p={sp:.4f})")
else:
    print("Insufficient MENA rows for correlation (need ≥ 3).")
    pr = sr = np.nan

if len(mena_df) >= 3:
    pr2, pp2 = stats.pearsonr(mena_df['age'], mena_df['avg_likert'])
    sr2, sp2 = stats.spearmanr(mena_df['age'], mena_df['avg_likert'])
    print(f"\nMENA  age vs avg_likert_response:")
    print(f"  Pearson r = {pr2:.2f} (p={pp2:.4f}),  Spearman rho = {sr2:.2f} (p={sp2:.4f})")
else:
    pr2 = sr2 = np.nan

# Note: MENA data has no income column
print("\nNote: MENA dataset has no annual_income column; age-income correlation cannot be computed.")

# ============================================================================
# Build markdown report
# ============================================================================

METHOD_CODE = """\
```python
# --- Occupation depends on gender ---
if persona['gender'] == 'Male':
    dominant_occupation_index = 1  # Engineer dominant for males
else:
    dominant_occupation_index = 2  # Teacher dominant for females
occ_probs = generate_categorical_distribution_i(categorical_factor, len(occupations),
                                                dominant_index=dominant_occupation_index)
persona['occupation'] = np.random.choice(occupations, p=occ_probs)

# --- Income depends on age + occupation via a deterministic formula ---
base_income = ((age - age_range[0]) / (age_range[1] - age_range[0])) \
              * (income_range[1] - income_range[0]) + income_range[0]
occupation_income_multiplier = {
    'Student': 0.5, 'Engineer': 1.2, 'Teacher': 0.8,
    'Artist': 0.7, 'Manager': 1.5, 'Entrepreneur': 1.8
}
income_mean = base_income * occupation_income_multiplier[persona['occupation']]
income_std_dev = income_mean * numerical_factor * 0.1
persona['annual_income'] = int(np.clip(np.random.normal(income_mean, income_std_dev), *income_range))

# --- Tech savviness: same distribution regardless of age ---
likert_probs = generate_likert_distribution_i(likert_factor)
persona['tech_savviness'] = np.random.choice(tech_savviness_scale, p=likert_probs)
```"""

corr_table  = summary.rename(columns={
    'condition': 'Condition',
    'pair': 'Attribute Pair',
    'mean_pearson_r': 'Mean Pearson r',
    'mean_spearman_rho': 'Mean Spearman ρ'
})

md = []
md.append("# Holism Experiment: Correlation-Induction Method\n\n")
md.append(f"**Seed:** {SEED}\n\n")

md.append("## Step 1: Location of the Holism Experiment Code\n\n")
md.append("**File:** `Diversity_in_Personas.ipynb`\n\n")
md.append("- **Cell 54** — `generate_personas_with_dependencies()`: the 'correlated' persona generator.\n")
md.append("- **Cell 55** — `experiment_intercorrelation()`: orchestrates correlated vs. uncorrelated runs.\n")
md.append("- **Cells 15–18** — `generate_personas_with_feedback()`: the 'uncorrelated' baseline generator.\n\n")

md.append("## Step 2: How Correlation Is Actually Induced\n\n")
md.append("### Method\n\n")
md.append("**Not a Gaussian copula.** The method uses three explicit deterministic rules:\n\n")
md.append("1. **Gender → Occupation** (categorical dependency):\n")
md.append("   Male personas are assigned a *shifted* categorical distribution with `Engineer` as "
           "the dominant occupation; Female personas use `Teacher` as dominant. "
           "The shift is controlled by `generate_categorical_distribution_i(..., dominant_index=)`.\n\n")
md.append("2. **Age + Occupation → Income** (formula-based dependency):\n")
md.append("   `base_income` is a *linear function of age* (older → higher base). "
           "It is then scaled by a per-occupation multiplier "
           "(`Student` 0.5, `Engineer` 1.2, `Teacher` 0.8, `Artist` 0.7, `Manager` 1.5, `Entrepreneur` 1.8). "
           "The result is the mean of a Normal draw with `std = mean * numerical_factor * 0.1`. "
           "This directly induces positive age-income and occupation-income correlations.\n\n")
md.append("3. **Age → Tech savviness** (notionally age-dependent, but actually **not implemented**):\n")
md.append("   The code contains an `if/elif/else` ladder keyed on age bands "
           "(`age < 30`, `age < 50`, `else`) but all three branches call "
           "`generate_likert_distribution_i(likert_factor)` with the **same arguments**, "
           "so tech savviness is drawn from *exactly the same distribution* regardless of age. "
           "The intended age-tech correlation is present in code structure but produces no actual correlation.\n\n")

md.append("### No Explicit Target Correlations in the Code\n\n")
md.append("There are **no numerical target correlations** (e.g., r = .40) anywhere in the code. "
           "Correlation emerges from the deterministic formulas described above.\n\n")

md.append("### Relevant Code Excerpt (Cell 54)\n\n")
md.append(METHOD_CODE + "\n\n")

md.append("## Step 3: Achieved Correlations\n\n")
md.append(f"Averaged over {N_SETS} sets of {N_PERSONAS} personas each, diversity level = '{DIV}'.\n")
md.append("Occupation encoded as integer rank: Student=0, Engineer=1, Teacher=2, Artist=3, Manager=4, Entrepreneur=5.\n\n")
md.append(corr_table.to_markdown(index=False))
md.append("\n\n")

md.append("## Step 4: MENA Real-World Dataset Correlations\n\n")
md.append("**Available columns in MENA Excel:** Age (bracket), Gender, Country, Education level, "
           "hours on social media, hours on internet, and Likert attitude items. "
           "**No annual_income column exists** — age-income correlation cannot be computed.\n\n")
md.append("Proxy used for technology engagement: **hours on internet per day**.\n\n")
md.append(f"| Pair | Pearson r | Spearman ρ | n |\n")
md.append(f"|------|-----------|------------|---|\n")
md.append(f"| age vs hours_internet | {pr:.2f} | {sr:.2f} | {len(mena_df)} |\n")
md.append(f"| age vs avg_likert_response | {pr2:.2f} | {sr2:.2f} | {len(mena_df)} |\n")
md.append(f"| age vs annual_income | N/A | N/A | — column absent |\n\n")

md.append("## Step 5: Verdict\n\n")
md.append("**The draft paragraph's description does NOT match the code.**\n\n")
md.append("| Draft claim | Reality |\n")
md.append("|-------------|--------|\n")
md.append("| Gaussian copula sampling | **Not used.** Correlation is induced by explicit deterministic formulas: linear age→income scaling and per-occupation income multipliers. |\n")
md.append("| age–income target r = .40 | **No target values in code.** Achieved mean Pearson r ≈ ")
corr_row = summary[(summary['condition']=='correlated') & (summary['pair']=='age vs annual_income')]
ai_r = corr_row['mean_pearson_r'].values[0] if len(corr_row) else '?'
md.append(f"{ai_r} (medium diversity). |\n")
md.append("| age–tech target r = −.30 | **Not implemented.** Code structure implies intent but all age bands sample from identical distribution, yielding r ≈ 0. |\n")
corr_row2 = summary[(summary['condition']=='correlated') & (summary['pair']=='annual_income vs occupation_num')]
inc_occ_r = corr_row2['mean_pearson_r'].values[0] if len(corr_row2) else '?'
md.append(f"| income–occupation target r = .35 | **No target, but correlation is present** via occupation multipliers. Achieved mean Pearson r ≈ {inc_occ_r}. |\n\n")

md.append("### Proposed replacement sentences\n\n")
md.append("> To simulate attribute interdependence, we used a formula-based dependency scheme: "
           "each persona's income was set as a linear function of age scaled by an "
           "occupation-specific multiplier (Engineer ×1.2, Manager ×1.5, Student ×0.5, etc.), "
           f"yielding a mean achieved age–income Pearson r ≈ {ai_r} and "
           f"income–occupation Pearson r ≈ {inc_occ_r} under medium diversity. "
           "Occupation was also made gender-dependent through shifted categorical distributions. "
           "No copula-based sampling was employed, and no explicit target correlations were specified.\n\n")

markdown_content = ''.join(md)

with open('/home/user/psdm/holism_correlations.md', 'w') as f:
    f.write(markdown_content)

print("\n" + "=" * 80)
print("FULL REPORT")
print("=" * 80)
print(markdown_content)
print("Saved to holism_correlations.md")
