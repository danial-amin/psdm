# Holism Experiment: Correlation-Induction Method

**Seed:** 42

## Step 1: Location of the Holism Experiment Code

**File:** `Diversity_in_Personas.ipynb`

- **Cell 54** — `generate_personas_with_dependencies()`: the 'correlated' persona generator.
- **Cell 55** — `experiment_intercorrelation()`: orchestrates correlated vs. uncorrelated runs.
- **Cells 15–18** — `generate_personas_with_feedback()`: the 'uncorrelated' baseline generator.

## Step 2: How Correlation Is Actually Induced

### Method

**Not a Gaussian copula.** The method uses three explicit deterministic rules:

1. **Gender → Occupation** (categorical dependency):
   Male personas are assigned a *shifted* categorical distribution with `Engineer` as the dominant occupation; Female personas use `Teacher` as dominant. The shift is controlled by `generate_categorical_distribution_i(..., dominant_index=)`.

2. **Age + Occupation → Income** (formula-based dependency):
   `base_income` is a *linear function of age* (older → higher base). It is then scaled by a per-occupation multiplier (`Student` 0.5, `Engineer` 1.2, `Teacher` 0.8, `Artist` 0.7, `Manager` 1.5, `Entrepreneur` 1.8). The result is the mean of a Normal draw with `std = mean * numerical_factor * 0.1`. This directly induces positive age-income and occupation-income correlations.

3. **Age → Tech savviness** (notionally age-dependent, but actually **not implemented**):
   The code contains an `if/elif/else` ladder keyed on age bands (`age < 30`, `age < 50`, `else`) but all three branches call `generate_likert_distribution_i(likert_factor)` with the **same arguments**, so tech savviness is drawn from *exactly the same distribution* regardless of age. The intended age-tech correlation is present in code structure but produces no actual correlation.

### No Explicit Target Correlations in the Code

There are **no numerical target correlations** (e.g., r = .40) anywhere in the code. Correlation emerges from the deterministic formulas described above.

### Relevant Code Excerpt (Cell 54)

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
base_income = ((age - age_range[0]) / (age_range[1] - age_range[0]))               * (income_range[1] - income_range[0]) + income_range[0]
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
```

## Step 3: Achieved Correlations

Averaged over 10 sets of 50 personas each, diversity level = 'medium'.
Occupation encoded as integer rank: Student=0, Engineer=1, Teacher=2, Artist=3, Manager=4, Entrepreneur=5.

| Condition    | Attribute Pair                  |   Mean Pearson r |   Mean Spearman ρ |
|:-------------|:--------------------------------|-----------------:|------------------:|
| correlated   | age vs annual_income            |             0.58 |              0.56 |
| correlated   | age vs tech_savviness           |             0.03 |              0.03 |
| correlated   | annual_income vs occupation_num |             0.36 |              0.13 |
| uncorrelated | age vs annual_income            |             0.03 |              0.02 |
| uncorrelated | age vs tech_savviness           |             0.07 |              0.09 |
| uncorrelated | annual_income vs occupation_num |             0    |              0.04 |

## Step 4: MENA Real-World Dataset Correlations

**Available columns in MENA Excel:** Age (bracket), Gender, Country, Education level, hours on social media, hours on internet, and Likert attitude items. **No annual_income column exists** — age-income correlation cannot be computed.

Proxy used for technology engagement: **hours on internet per day**.

| Pair | Pearson r | Spearman ρ | n |
|------|-----------|------------|---|
| age vs hours_internet | -0.31 | -0.06 | 15 |
| age vs avg_likert_response | -0.02 | -0.04 | 15 |
| age vs annual_income | N/A | N/A | — column absent |

## Step 5: Verdict

**The draft paragraph's description does NOT match the code.**

| Draft claim | Reality |
|-------------|--------|
| Gaussian copula sampling | **Not used.** Correlation is induced by explicit deterministic formulas: linear age→income scaling and per-occupation income multipliers. |
| age–income target r = .40 | **No target values in code.** Achieved mean Pearson r ≈ 0.58 (medium diversity). |
| age–tech target r = −.30 | **Not implemented.** Code structure implies intent but all age bands sample from identical distribution, yielding r ≈ 0. |
| income–occupation target r = .35 | **No target, but correlation is present** via occupation multipliers. Achieved mean Pearson r ≈ 0.36. |

### Proposed replacement sentences

> To simulate attribute interdependence, we used a formula-based dependency scheme: each persona's income was set as a linear function of age scaled by an occupation-specific multiplier (Engineer ×1.2, Manager ×1.5, Student ×0.5, etc.), yielding a mean achieved age–income Pearson r ≈ 0.58 and income–occupation Pearson r ≈ 0.36 under medium diversity. Occupation was also made gender-dependent through shifted categorical distributions. No copula-based sampling was employed, and no explicit target correlations were specified.

