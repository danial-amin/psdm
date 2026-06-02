# PSDM Paper Revision: Statistical Results

**Seed**: 42

## Table 1: ICC(2,1) for Bootstrap Consistency Experiment

Two-way random-effects, single-rater ICC (Type: ICC(A,1) in pingouin)
for 3 diversity conditions (low/medium/high) across 1000 bootstrap replicates.
n=10 personas per set. Treating bootstrap replicates as raters and
diversity conditions as targets.

| Metric   |   ICC(2,1) | 95% CI         |   p-value |
|:---------|-----------:|:---------------|----------:|
| GSI      |      0.931 | [0.780, 1.000] |         0 |
| RQE      |      0.911 | [0.730, 1.000] |         0 |
| KLD      |      0.817 | [0.550, 0.990] |         0 |
| JSI      |      0.464 | [0.190, 0.970] |         0 |
| CS       |      0.336 | [0.120, 0.950] |         0 |

## Table 2: Bootstrap 95% CIs for MENA Real-World Persona Sets

Percentile bootstrap confidence intervals (B=10,000) for 5-persona MENA sets.
Note: Wide CIs are expected due to small sample size (n=5).

### Low Diversity

| Metric   |   Point Estimate | 95% CI         |
|:---------|-----------------:|:---------------|
| GSI      |            0.513 | [0.240, 0.640] |
| RQE      |            0.473 | [0.320, 0.598] |
| KLD      |            0.21  | [0.152, 0.318] |
| JSI      |            0     | [0.000, 0.000] |
| CS       |            0.5   | [0.500, 0.500] |

### Medium Diversity

| Metric   |   Point Estimate | 95% CI         |
|:---------|-----------------:|:---------------|
| GSI      |            0.547 | [0.240, 0.680] |
| RQE      |            0.544 | [0.320, 0.630] |
| KLD      |            0.143 | [0.083, 0.255] |
| JSI      |            0     | [0.000, 0.000] |
| CS       |            0.5   | [0.500, 0.500] |

### High Diversity

| Metric   |   Point Estimate | 95% CI         |
|:---------|-----------------:|:---------------|
| GSI      |            0.577 | [0.320, 0.720] |
| RQE      |            0.484 | [0.320, 0.568] |
| KLD      |            0.176 | [0.104, 0.277] |
| JSI      |            0     | [0.000, 0.000] |
| CS       |            0.5   | [0.500, 0.500] |

