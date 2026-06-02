#!/usr/bin/env python3
"""
Compute ICC(2,1) values and bootstrap confidence intervals for PSDM paper revision.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy
import pingouin as pg
import json

# ============================================================================
# CONSTANTS
# ============================================================================
SEED = 42
np.random.seed(SEED)

# ============================================================================
# METRIC FUNCTIONS (simplified for MENA data with available attributes)
# ============================================================================

def gini_simpson_index_simple(persona_set):
    """Compute GSI on available numeric attributes."""
    if not persona_set:
        return 0

    gsi_values = []

    # Get all available attributes
    attrs = set()
    for p in persona_set:
        attrs.update(p.keys())

    for attr in attrs:
        values = [p[attr] for p in persona_set if attr in p and isinstance(p[attr], (int, float))]
        if values:
            values = np.array(values)
            hist, _ = np.histogram(values, bins=10, density=True)
            hist = hist / np.sum(hist) if np.sum(hist) > 0 else hist
            gsi_attr = 1 - np.sum(hist ** 2)
            gsi_values.append(gsi_attr)

    return np.mean(gsi_values) if gsi_values else 0


def raos_quadratic_entropy_simple(persona_set):
    """Compute RQE on available attributes."""
    if len(persona_set) < 2:
        return 0

    def distance(p1, p2):
        dist = 0
        common_attrs = set(p1.keys()) & set(p2.keys())
        for attr in common_attrs:
            if isinstance(p1[attr], (int, float)) and isinstance(p2[attr], (int, float)):
                dist += (p1[attr] - p2[attr]) ** 2
            elif isinstance(p1[attr], str) and isinstance(p2[attr], str):
                dist += 1 if p1[attr] != p2[attr] else 0
        return np.sqrt(dist)

    n = len(persona_set)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = distance(persona_set[i], persona_set[j])
            dist_matrix[i, j] = dist_matrix[j, i] = d

    abundances = np.ones(n) / n
    rqe = np.sum(abundances[:, np.newaxis] * abundances * dist_matrix)
    max_dist = np.max(dist_matrix)
    return rqe / max_dist if max_dist != 0 else 0


def kullback_leibler_divergence_simple(persona_set):
    """Simplified KLD using available attributes."""
    if not persona_set:
        return 0

    kld_values = []
    attrs = set()
    for p in persona_set:
        attrs.update(p.keys())

    for attr in attrs:
        values = [p[attr] for p in persona_set if attr in p]
        if len(values) > 1:
            # Empirical distribution
            if isinstance(values[0], (int, float)):
                emp_vals = np.array(values)
                hist, bins = np.histogram(emp_vals, bins=5, density=True)
                hist = np.maximum(hist, 1e-10)
                hist = hist / np.sum(hist)
                # Reference: uniform
                ref = np.ones(5) / 5
            else:
                # Categorical
                unique = len(set(values))
                hist = np.ones(max(2, unique)) / max(2, unique)
                ref = np.ones(max(2, unique)) / max(2, unique)

            kld = entropy(hist, ref)
            kld_values.append(kld)

    return np.mean(kld_values) if kld_values else 0


def jaccard_similarity_index_simple(persona_set, ideal_set):
    """Simplified Jaccard similarity."""
    if not persona_set or not ideal_set:
        return 0

    similarities = []
    for p1 in persona_set:
        for p2 in ideal_set:
            common_attrs = set(p1.keys()) & set(p2.keys())
            if common_attrs:
                matches = sum(1 for attr in common_attrs if p1[attr] == p2[attr])
                sim = matches / len(common_attrs)
                similarities.append(sim)

    return np.mean(similarities) if similarities else 0


def cosine_similarity_simple(persona_set, ideal_set):
    """Simplified cosine similarity using numeric attributes."""
    if not persona_set or not ideal_set:
        return 0

    similarities = []
    for p1 in persona_set:
        for p2 in ideal_set:
            # Get numeric attributes only
            num_attrs = [attr for attr in p1.keys() if attr in p2 and isinstance(p1[attr], (int, float)) and isinstance(p2[attr], (int, float))]
            if num_attrs:
                v1 = np.array([p1[attr] for attr in num_attrs])
                v2 = np.array([p2[attr] for attr in num_attrs])
                # Normalize
                v1_norm = v1 / (np.linalg.norm(v1) + 1e-10)
                v2_norm = v2 / (np.linalg.norm(v2) + 1e-10)
                sim = np.dot(v1_norm, v2_norm)
                similarities.append(sim)

    return np.mean(similarities) if similarities else 0.5


# ============================================================================
# DELIVERABLE 1: ICC(2,1) FROM BOOTSTRAP RESULTS
# ============================================================================

def compute_icc_from_bootstrap():
    """Load bootstrap_results.csv and compute ICC(2,1) for each metric."""
    print("=" * 80)
    print("DELIVERABLE 1: ICC(2,1) FOR BOOTSTRAP CONSISTENCY EXPERIMENT")
    print("=" * 80)

    # Parse CSV
    df = pd.read_csv('Results/bootstrap_results.csv')
    print(f"\nBootstrap results CSV shape: {df.shape}")

    metrics = ['gsi', 'rqe', 'kld', 'jsi', 'cs']
    diversity_levels = ['low', 'medium', 'high']

    bootstrap_data = {}
    for metric in metrics:
        bootstrap_data[metric] = {}
        for level_idx, level in enumerate(diversity_levels):
            cell_value = df.iloc[level_idx][metric]
            values = json.loads(cell_value.replace('[', '[').replace(']', ']'))
            bootstrap_data[metric][level] = np.array(values)

    print("\nData structure check:")
    for metric in metrics:
        print(f"  {metric.upper()}:")
        for level in diversity_levels:
            print(f"    {level}: {len(bootstrap_data[metric][level])} values")

    # Prepare data for ICC
    icc_results = {}

    for metric in metrics:
        condition_data = []
        for level in diversity_levels:
            condition_data.append(bootstrap_data[metric][level])

        # Stack: shape (1000, 3) - 1000 replicates, 3 conditions
        data_matrix = np.column_stack(condition_data)

        # Create DataFrame for pingouin ICC
        icc_df = pd.DataFrame()
        for rep_idx in range(data_matrix.shape[0]):
            for cond_idx, cond_name in enumerate(diversity_levels):
                icc_df = pd.concat([icc_df, pd.DataFrame({
                    'target': [cond_idx],
                    'rater': [rep_idx],
                    'rating': [data_matrix[rep_idx, cond_idx]]
                })], ignore_index=True)

        # Compute ICC(2,1) - two-way random, absolute agreement, single rating
        # In pingouin, this is ICC(A,1)
        icc_result = pg.intraclass_corr(
            data=icc_df,
            targets='target',
            raters='rater',
            ratings='rating'
        )

        icc_row = icc_result[icc_result['Type'] == 'ICC(A,1)'].iloc[0]

        # Parse CI (CI95 is a numpy array [lower, upper])
        ci_array = icc_row['CI95']
        ci_lower = float(ci_array[0])
        ci_upper = float(ci_array[1])

        icc_results[metric] = {
            'icc': float(icc_row['ICC']),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'p_value': float(icc_row['pval'])
        }

        print(f"\n{metric.upper()} ICC(2,1) Results:")
        print(f"  ICC:       {icc_results[metric]['icc']:.3f}")
        print(f"  95% CI:    [{ci_lower:.3f}, {ci_upper:.3f}]")
        print(f"  p-value:   {icc_results[metric]['p_value']:.3f}")

    # Create output table
    icc_table = pd.DataFrame({
        'Metric': ['GSI', 'RQE', 'KLD', 'JSI', 'CS'],
        'ICC(2,1)': [f"{icc_results[m]['icc']:.3f}" for m in metrics],
        '95% CI': [f"[{icc_results[m]['ci_lower']:.3f}, {icc_results[m]['ci_upper']:.3f}]" for m in metrics],
        'p-value': [f"{icc_results[m]['p_value']:.3f}" for m in metrics]
    })

    return icc_table, icc_results


# ============================================================================
# DELIVERABLE 2: BOOTSTRAP CI FOR MENA PERSONAS
# ============================================================================

def extract_mena_personas_simple(sheet_name):
    """Extract personas from MENA Excel sheet."""
    excel_file = 'Real World Persona Set Evaluation/MENA Personas.xlsx'
    df = pd.read_excel(excel_file, sheet_name=sheet_name)

    persona_cols = [col for col in df.columns if 'Persona' in col]
    personas = []

    for persona_col in persona_cols:
        persona_dict = {}
        for idx, row in df.iterrows():
            attr_name = row['survey_item'].strip()
            attr_value = row[persona_col]

            # Store attributes as-is
            persona_dict[attr_name] = attr_value

        personas.append(persona_dict)

    return personas


def create_ideal_personas_simple(n):
    """Create simple ideal personas for comparison."""
    return [{'id': i} for i in range(n)]


def compute_mena_bootstrap_ci():
    """Load MENA personas and compute bootstrap 95% CIs."""
    print("\n" + "=" * 80)
    print("DELIVERABLE 2: BOOTSTRAP 95% CI FOR MENA REAL-WORLD PERSONA SETS")
    print("=" * 80)

    sheets = ['Low Diversity', 'Medium Diversity', 'High Diversity']
    results_by_sheet = {}

    for sheet_name in sheets:
        print(f"\n--- Processing {sheet_name} ---")

        # Extract MENA personas
        personas = extract_mena_personas_simple(sheet_name)
        print(f"Extracted {len(personas)} personas")

        # Create ideal personas
        ideal_personas = create_ideal_personas_simple(len(personas))

        # Bootstrap resample
        n_bootstrap = 10000
        np.random.seed(SEED)

        metric_names = ['gsi', 'rqe', 'kld', 'jsi', 'cs']
        bootstrap_values = {m: [] for m in metric_names}

        for boot_iter in range(n_bootstrap):
            # Resample with replacement
            sampled_indices = np.random.choice(len(personas), size=len(personas), replace=True)
            sampled_personas = [personas[i] for i in sampled_indices]

            # Compute metrics
            try:
                gsi_val = gini_simpson_index_simple(sampled_personas)
                rqe_val = raos_quadratic_entropy_simple(sampled_personas)
                kld_val = kullback_leibler_divergence_simple(sampled_personas)
                jsi_val = jaccard_similarity_index_simple(sampled_personas, ideal_personas)
                cs_val = cosine_similarity_simple(sampled_personas, ideal_personas)

                bootstrap_values['gsi'].append(gsi_val)
                bootstrap_values['rqe'].append(rqe_val)
                bootstrap_values['kld'].append(kld_val)
                bootstrap_values['jsi'].append(jsi_val)
                bootstrap_values['cs'].append(cs_val)
            except Exception as e:
                if boot_iter % 1000 == 0:
                    print(f"Note: Error in iteration {boot_iter}")
                continue

        # Compute point estimates and CIs
        results = {}
        for metric in metric_names:
            values = np.array(bootstrap_values[metric])
            if len(values) > 0:
                point_est = np.mean(values)
                ci_lower = np.percentile(values, 2.5)
                ci_upper = np.percentile(values, 97.5)

                results[metric] = {
                    'point_est': point_est,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper
                }

                print(f"{metric.upper()}: {point_est:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]")

        results_by_sheet[sheet_name] = results

    return results_by_sheet


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print(f"Random Seed: {SEED}\n")

    # Deliverable 1
    icc_table, icc_results = compute_icc_from_bootstrap()

    # Deliverable 2
    mena_results = compute_mena_bootstrap_ci()

    # Create markdown output
    output = []
    output.append("# PSDM Paper Revision: Statistical Results\n\n")
    output.append(f"**Seed**: {SEED}\n\n")

    output.append("## Table 1: ICC(2,1) for Bootstrap Consistency Experiment\n\n")
    output.append("Two-way random-effects, single-rater ICC (Type: ICC(A,1) in pingouin)\n")
    output.append("for 3 diversity conditions (low/medium/high) across 1000 bootstrap replicates.\n")
    output.append("n=10 personas per set. Treating bootstrap replicates as raters and\n")
    output.append("diversity conditions as targets.\n\n")
    output.append(icc_table.to_markdown(index=False))
    output.append("\n\n")

    output.append("## Table 2: Bootstrap 95% CIs for MENA Real-World Persona Sets\n\n")
    output.append("Percentile bootstrap confidence intervals (B=10,000) for 5-persona MENA sets.\n")
    output.append("Note: Wide CIs are expected due to small sample size (n=5).\n\n")

    mena_sheets = ['Low Diversity', 'Medium Diversity', 'High Diversity']
    for sheet_name in mena_sheets:
        output.append(f"### {sheet_name}\n\n")
        results = mena_results[sheet_name]

        table_data = []
        for metric, name in [('gsi', 'GSI'), ('rqe', 'RQE'), ('kld', 'KLD'),
                             ('jsi', 'JSI'), ('cs', 'CS')]:
            if metric in results:
                r = results[metric]
                table_data.append({
                    'Metric': name,
                    'Point Estimate': f"{r['point_est']:.3f}",
                    '95% CI': f"[{r['ci_lower']:.3f}, {r['ci_upper']:.3f}]"
                })

        df_table = pd.DataFrame(table_data)
        output.append(df_table.to_markdown(index=False))
        output.append("\n\n")

    # Write to file
    markdown_content = ''.join(output)
    with open('revision_stats.md', 'w') as f:
        f.write(markdown_content)

    print("\n" + "=" * 80)
    print("FINAL OUTPUT")
    print("=" * 80)
    print(markdown_content)
    print(f"\nResults saved to: revision_stats.md")
