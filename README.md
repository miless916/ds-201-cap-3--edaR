README
================

# What Makes a Good Wine? Exploratory Data Analysis of the UCI Wine Quality Data

**Author(s):** Miles Nienstadt

**Scenario:** A wine producer has hired us to understand which measurable chemical properties are associated with higher wine quality. We follow the data science process: Business Understanding → Data Understanding → Data Preparation → Modeling + Evaluation (EDA and hypothesis testing) → Deployment.

``` r
library(tidyverse)  # data wrangling (dplyr, tidyr) + plotting (ggplot2)
library(car)        # leveneTest() for equal-variance checks
library(knitr)      # kable() for clean tables in the README
```

------------------------------------------------------------------------

## 1. Business Understanding

The data come from red and white **Vinho Verde** wines from northern Portugal (Cortez et al., 2009). Each wine’s quality score is the median of at least three ratings from trained tasters, on a 0–10 scale. The inputs are lab (physicochemical) measurements only. There is no data on grape variety, price or brand.

From background reading, these factors are commonly linked to wine quality:

- **Alcohol:** Adds body and warmth; higher alcohol increases perceived body and viscosity (Gawel et al., 2007). Alcohol content itself depends largely on grape ripeness, since grape sugar is what fermentation turns into alcohol (Jordão et al., 2015).
- **Volatile acidity:** Mostly acetic acid, the acid responsible for the smell and taste of vinegar. Too much is treated as a wine fault (Penn State Extension, 2025).
- **Fixed acidity and citric acid:** Add freshness and crispness. Balance matters more than the absolute level.
- **Residual sugar:** Sugar left after fermentation, which sets sweetness. It matters more for white wines.
- **Sulfur dioxide and sulphates:** Used as preservatives and antimicrobials. Too much free SO₂ can be smelled and tasted.
- **Chlorides:** Salt content. High levels can taste salty.
- **Density:** Depends mostly on alcohol (which lowers it) and sugar (which raises it).

**Business questions:**

1.  Which chemical properties are most strongly associated with quality?
2.  Are the drivers of quality the **same** for red and white wines, or should the producer manage them differently?
3.  Are some apparent drivers actually just stand-ins for another variable?

------------------------------------------------------------------------

## 2. Data Understanding

### Loading the data

The data load straight from the UCI repository, so the analysis is reproducible.

``` r
url_red   <- "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
url_white <- "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"

red   <- read.csv(url_red,   sep = ";")
white <- read.csv(url_white, sep = ";")
```

### General information

``` r
tibble(Dataset  = c("Red", "White"),
       Samples  = c(nrow(red), nrow(white)),
       Features = c(ncol(red), ncol(white))) %>%
  kable()
```

| Dataset | Samples | Features |
|:--------|--------:|---------:|
| Red     |    1599 |       12 |
| White   |    4898 |       12 |

``` r
str(red)
```

    ## 'data.frame':    1599 obs. of  12 variables:
    ##  $ fixed.acidity       : num  7.4 7.8 7.8 11.2 7.4 7.4 7.9 7.3 7.8 7.5 ...
    ##  $ volatile.acidity    : num  0.7 0.88 0.76 0.28 0.7 0.66 0.6 0.65 0.58 0.5 ...
    ##  $ citric.acid         : num  0 0 0.04 0.56 0 0 0.06 0 0.02 0.36 ...
    ##  $ residual.sugar      : num  1.9 2.6 2.3 1.9 1.9 1.8 1.6 1.2 2 6.1 ...
    ##  $ chlorides           : num  0.076 0.098 0.092 0.075 0.076 0.075 0.069 0.065 0.073 0.071 ...
    ##  $ free.sulfur.dioxide : num  11 25 15 17 11 13 15 15 9 17 ...
    ##  $ total.sulfur.dioxide: num  34 67 54 60 34 40 59 21 18 102 ...
    ##  $ density             : num  0.998 0.997 0.997 0.998 0.998 ...
    ##  $ pH                  : num  3.51 3.2 3.26 3.16 3.51 3.51 3.3 3.39 3.36 3.35 ...
    ##  $ sulphates           : num  0.56 0.68 0.65 0.58 0.56 0.56 0.46 0.47 0.57 0.8 ...
    ##  $ alcohol             : num  9.4 9.8 9.8 9.8 9.4 9.4 9.4 10 9.5 10.5 ...
    ##  $ quality             : int  5 5 5 6 5 5 5 7 7 5 ...

Each file has 11 input features and 1 target (`quality`). Every input is numeric (continuous). `quality` is an integer score.

### Feature descriptions and data types

| Feature              | Description                                | Data Type |
|:---------------------|:-------------------------------------------|:----------|
| fixed.acidity        | Tartaric acid (g/dm³)                      | Ratio     |
| volatile.acidity     | Acetic acid (g/dm³)                        | Ratio     |
| citric.acid          | Citric acid (g/dm³)                        | Ratio     |
| residual.sugar       | Sugar remaining after fermentation (g/dm³) | Ratio     |
| chlorides            | Sodium chloride (g/dm³)                    | Ratio     |
| free.sulfur.dioxide  | Free SO₂ (mg/dm³)                          | Ratio     |
| total.sulfur.dioxide | Free + bound SO₂ (mg/dm³)                  | Ratio     |
| density              | Density (g/cm³)                            | Ratio     |
| pH                   | Acidity on a log scale                     | Interval  |
| sulphates            | Potassium sulphate (g/dm³)                 | Ratio     |
| alcohol              | Alcohol (% by volume)                      | Ratio     |
| quality              | Median sensory score (0–10)                | Ordinal   |
| type (created)       | Red or white                               | Nominal   |

*Why these types?* Concentrations have a true zero (0 g/dm³ means none of the substance), so they are **ratio**. pH is a log scale with no meaningful “absence” point, so it’s treated as **interval**. `quality` has an order, but the gap between a 5 and a 6 isn’t guaranteed to equal the gap between a 6 and a 7, so it’s **ordinal**. That’s why the tests below use rank-based (non-parametric) methods wherever `quality` is involved.

------------------------------------------------------------------------

## 3. Data Preparation

``` r
# Combine the two files with a type label so red and white can be compared
wine_raw <- bind_rows(
  red   %>% mutate(type = "red"),
  white %>% mutate(type = "white")
)

# Check for missing values
sum(is.na(wine_raw))
```

    ## [1] 0

``` r
# Check for duplicate rows (identical on every feature, quality and type)
sum(duplicated(wine_raw))
```

    ## [1] 1177

``` r
wine_raw %>% filter(duplicated(.)) %>% count(type)
```

    ##    type   n
    ## 1   red 240
    ## 2 white 937

``` r
# Drop duplicates, keeping one copy of each wine
wine <- wine_raw %>%
  distinct() %>%
  mutate(
    type = factor(type),
    # Group quality into three categories for group comparisons
    quality_cat = case_when(
      quality <= 5 ~ "Low",
      quality == 6 ~ "Medium",
      quality >= 7 ~ "High"
    ),
    quality_cat = factor(quality_cat, levels = c("Low", "Medium", "High"))
  )

# Rebuild the red and white data frames from the de-duplicated data
# (H3 and H5 use these directly)
red   <- wine %>% filter(type == "red")
white <- wine %>% filter(type == "white")

tibble(Dataset = c("Red", "White", "Total"),
       `Rows before` = c(sum(wine_raw$type == "red"), sum(wine_raw$type == "white"), nrow(wine_raw)),
       `Rows after`  = c(nrow(red), nrow(white), nrow(wine))) %>%
  kable()
```

| Dataset | Rows before | Rows after |
|:--------|------------:|-----------:|
| Red     |        1599 |       1359 |
| White   |        4898 |       3961 |
| Total   |        6497 |       5320 |

**Decisions made:**

- **Missing values:** None, so no imputation was needed.
- **Duplicates:** 1,177 rows (~18%) are exact duplicates of another row on every one of the 11 lab measurements, the quality score and the wine type. Matching on all of these continuous measurements by coincidence is very unlikely, so these are most plausibly the same wine entered more than once (a data issue). Keeping them would treat one wine as several independent observations and overstate statistical significance, so this analysis **drops** them and keeps one copy of each wine. All results below use the de-duplicated data.
- **Quality categories:** `quality` is grouped as Low (≤5), Medium (6) and High (≥7). Few wines score at the extremes (3, 4, 8, 9), so tests on individual scores would rest on very small groups.
- **Combining red and white:** The two files are stacked with a `type` column so the analysis can test whether quality drivers differ by wine type.

``` r
wine %>% count(type, quality_cat) %>%
  pivot_wider(names_from = quality_cat, values_from = n) %>%
  kable()
```

| type  |  Low | Medium | High |
|:------|-----:|-------:|-----:|
| red   |  640 |    535 |  184 |
| white | 1348 |   1788 |  825 |

------------------------------------------------------------------------

## 4. Modeling + Evaluation (EDA and Hypothesis Testing)

### 4.1 How is quality distributed?

``` r
wine %>%
  count(type, quality) %>%
  group_by(type) %>%
  mutate(pct = n / sum(n)) %>%          # share of each wine type's total
  ungroup() %>%
  ggplot(aes(x = factor(quality), y = pct, fill = type)) +
  geom_col(position = position_dodge(preserve = "single")) +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c(red = "#8B1A1A", white = "#E6C35C")) +
  labs(title = "Distribution of Quality Scores by Wine Type (% within type)",
       x = "Quality score", y = "Percent of wines", fill = "Type") +
  theme_minimal()
```

<img src="README_files/figure-gfm/quality-dist-1.png" alt="" style="display: block; margin: auto;" />

Wine quality distribution differs somewhat between whites and reds, so we keep wine type in the analysis and compare the two types where the EDA suggests they behave differently. Additionally, most wines are clustered at scores 5–6 with very few at the extremes, which is why we group quality into Low / Medium / High rather than testing each score separately.

### 4.2 How are the features distributed?

``` r
wine %>%
  pivot_longer(fixed.acidity:alcohol, names_to = "feature", values_to = "value") %>%
  ggplot(aes(x = value, fill = type)) +
  geom_density(alpha = 0.5) +
  facet_wrap(~ feature, scales = "free", ncol = 3) +
  scale_fill_manual(values = c(red = "#8B1A1A", white = "#E6C35C")) +
  labs(title = "Feature Distributions by Wine Type", x = NULL, y = "Density") +
  theme_minimal()
```

<img src="README_files/figure-gfm/feature-dists-1.png" alt="" style="display: block; margin: auto;" />

Most features are **right-skewed**: chlorides, residual sugar, free and total SO₂, sulphates and volatile acidity all have long right tails, and alcohol is mildly right-skewed. pH is the only feature that looks roughly symmetric. A few extreme outliers stand out (density near 1.04, chlorides up to 0.6, free SO₂ near 290). This skewness is an early warning that normality-based tests (t-test, ANOVA) may not be appropriate.

Red and white wines also differ chemically. Whites have much higher **free and total SO₂** (total SO₂ centered around 100–150 vs. under 50 for reds) and a much wider spread of **residual sugar**. Reds have higher **volatile acidity**, **fixed acidity**, **chlorides**, **pH** and **sulphates**. Since the two types have different chemical profiles, the same chemical may not affect quality the same way in both, which motivates comparing them.

### 4.3 Which features move with quality, and is it the same for red and white?

Spearman’s rank correlation is used because `quality` is ordinal and many features are skewed.

``` r
cor_by_type <- wine %>%
  pivot_longer(fixed.acidity:alcohol, names_to = "feature", values_to = "value") %>%
  group_by(type, feature) %>%
  summarise(rho = cor(value, quality, method = "spearman"), .groups = "drop")

ggplot(cor_by_type, aes(x = reorder(feature, rho), y = rho, fill = type)) +
  geom_col(position = "dodge") +
  coord_flip() +
  scale_fill_manual(values = c(red = "#8B1A1A", white = "#E6C35C")) +
  labs(title = "Spearman Correlation of Each Feature with Quality",
       x = NULL, y = "Spearman's rho", fill = "Type") +
  theme_minimal()
```

<img src="README_files/figure-gfm/cor-by-type-1.png" alt="" style="display: block; margin: auto;" />

**Alcohol** is the strongest positive correlate of quality for both types (ρ ≈ 0.49 red, ≈ 0.47 white), making it the most consistent quality signal in the data.

Several features matter for **one type but not the other**:

- **Sulphates** (ρ ≈ 0.38) and **citric acid** (ρ ≈ 0.22) are positively related to quality in reds but essentially zero in whites.
- **Volatile acidity** is the strongest negative correlate for reds (ρ ≈ −0.39), but only about half as strong for whites (ρ ≈ −0.19).
- **Density** (ρ ≈ −0.38) and **chlorides** (ρ ≈ −0.33) are more negative for whites than reds (≈ −0.19 and −0.21).

pH, fixed acidity, residual sugar and free SO₂ have weak correlations (\|ρ\| ≤ 0.14) that flip sign between types, so we don’t pursue them further. This plot motivates H1 (alcohol), H2 (volatile acidity in reds), H3 (sulphates by type), and H5 (density, the second-strongest white correlate, which may just reflect alcohol).

**Hypotheses generated from business understanding + EDA:**

- **H1:** Higher-quality wines have higher alcohol content.
- **H2:** Higher-quality red wines have lower volatile acidity.
- **H3:** Sulphates relate to quality differently in red and white wines.
- **H4:** The quality mix differs between red and white wines.
- **H5 (exploratory):** Density’s link with quality is mostly explained by alcohol.

------------------------------------------------------------------------

### H1: Alcohol vs. quality

``` r
ggplot(wine, aes(x = quality_cat, y = alcohol, fill = quality_cat)) +
  geom_boxplot(show.legend = FALSE) +
  facet_wrap(~ type) +
  labs(title = "Alcohol Content by Quality Category",
       x = "Quality category", y = "Alcohol (% vol)") +
  theme_minimal()
```

<img src="README_files/figure-gfm/h1-plot-1.png" alt="" style="display: block; margin: auto;" />

The boxplot shows the same staircase pattern for both types, which supports pooling red and white wines for this hypothesis.

**Checking assumptions.** A one-way ANOVA needs (1) roughly normal data in each group and (2) equal variances.

``` r
# Normality within each quality group (Shapiro-Wilk handles n between 3 and 5000)
wine %>%
  group_by(quality_cat) %>%
  summarise(n = n(),
            shapiro_W = shapiro.test(alcohol)$statistic,
            shapiro_p = format.pval(shapiro.test(alcohol)$p.value, eps = 1e-4)) %>%
  kable(digits = 4)
```

| quality_cat |    n | shapiro_W | shapiro_p |
|:------------|-----:|----------:|:----------|
| Low         | 1988 |    0.9213 | \< 1e-04  |
| Medium      | 2323 |    0.9727 | \< 1e-04  |
| High        | 1009 |    0.9870 | \< 1e-04  |

``` r
# Visual normality check
ggplot(wine, aes(sample = alcohol)) +
  stat_qq() + stat_qq_line(color = "red") +
  facet_wrap(~ quality_cat) +
  labs(title = "Q-Q Plots of Alcohol by Quality Category") +
  theme_minimal()
```

<img src="README_files/figure-gfm/h1-assumptions-1.png" alt="" style="display: block; margin: auto;" />

``` r
# Equal variances
leveneTest(alcohol ~ quality_cat, data = wine)
```

    ## Levene's Test for Homogeneity of Variance (center = median)
    ##         Df F value    Pr(>F)    
    ## group    2  112.65 < 2.2e-16 ***
    ##       5317                      
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

All three Shapiro-Wilk p-values are effectively zero (p \< 0.0001), so alcohol is **not normally distributed** within any quality group. With samples this large, Shapiro-Wilk flags even small departures from normality, so we also check the Q-Q plots. They confirm the problem: for **Low**, the points bend upward on the right (right skew: a long tail of unusually high-alcohol wines that still scored low). For **Medium** and **High**, the points flatten at both ends (an S-shape), because alcohol is bounded at around 8.5% at the bottom and about 14% at the top, with fewer extreme values than a normal distribution would have. Levene’s test is also highly significant (F = 112.65, p \< 2.2e-16), so the variances are unequal across groups. Since both ANOVA assumptions fail, we use the **Kruskal-Wallis test**, which compares rank distributions and does not require normality.

``` r
kw <- kruskal.test(alcohol ~ quality_cat, data = wine)
kw
```

    ## 
    ##  Kruskal-Wallis rank sum test
    ## 
    ## data:  alcohol by quality_cat
    ## Kruskal-Wallis chi-squared = 1302.3, df = 2, p-value < 2.2e-16

``` r
# Effect size: epsilon-squared for Kruskal-Wallis
eps2 <- unname(kw$statistic) / (nrow(wine) - 1)
eps2
```

    ## [1] 0.2448391

``` r
# Post-hoc: which pairs of groups differ? (Bonferroni corrects for multiple comparisons)
pairwise.wilcox.test(wine$alcohol, wine$quality_cat, p.adjust.method = "bonferroni")
```

    ## 
    ##  Pairwise comparisons using Wilcoxon rank sum test with continuity correction 
    ## 
    ## data:  wine$alcohol and wine$quality_cat 
    ## 
    ##        Low    Medium
    ## Medium <2e-16 -     
    ## High   <2e-16 <2e-16
    ## 
    ## P value adjustment method: bonferroni

``` r
# Strength of the relationship using the full 0-10 score
cor.test(wine$alcohol, wine$quality, method = "spearman", exact = FALSE)
```

    ## 
    ##  Spearman's rank correlation rho
    ## 
    ## data:  wine$alcohol and wine$quality
    ## S = 1.3055e+10, p-value < 2.2e-16
    ## alternative hypothesis: true rho is not equal to 0
    ## sample estimates:
    ##       rho 
    ## 0.4797832

**Conclusion:** The Kruskal-Wallis test is highly significant (χ² = 1302.3, df = 2, p \< 2.2e-16, ε² = 0.24, a large effect), so we **reject the null hypothesis** that alcohol content is the same across quality groups. Bonferroni-adjusted pairwise Wilcoxon tests show that **every pair** differs (all p \< 2e-16): High \> Medium \> Low, with medians of about 9.7%, 10.5% and 11.6% respectively. The pattern holds for both red and white wines (see boxplot). Spearman’s ρ = 0.480 (p \< 2.2e-16) indicates a moderate positive monotonic relationship between alcohol and quality.

Since the group spreads differ, the Kruskal-Wallis result is best read as “higher-quality wines **tend to have** higher alcohol”, not strictly as a difference in medians.

**For the producer:** Alcohol is the most consistent marker of quality across both wine types. This is a correlation, not a recipe: higher alcohol likely reflects riper grapes and more complete fermentation, which also affect flavor. So the lever is likely grape ripeness and fermentation management, not simply adding alcohol.

------------------------------------------------------------------------

### H2: Volatile acidity in red wines (High vs. Low quality)

The red wines are tested on their own because the EDA plot suggested volatile acidity matters more for reds.

``` r
red_hl <- wine %>%
  filter(type == "red", quality_cat != "Medium") %>%
  droplevels()

ggplot(red_hl, aes(x = quality_cat, y = volatile.acidity, fill = quality_cat)) +
  geom_boxplot(show.legend = FALSE) +
  labs(title = "Volatile Acidity: High vs. Low Quality Red Wines",
       x = "Quality category", y = "Volatile acidity (g/dm³)") +
  theme_minimal()
```

<img src="README_files/figure-gfm/h2-data-1.png" alt="" style="display: block; margin: auto;" />

``` r
# Normality per group
red_hl %>%
  group_by(quality_cat) %>%
  summarise(n = n(),
            shapiro_p = format.pval(shapiro.test(volatile.acidity)$p.value, eps = 1e-4)) %>%
  kable()
```

| quality_cat |   n | shapiro_p |
|:------------|----:|:----------|
| Low         | 640 | \< 1e-04  |
| High        | 184 | \< 1e-04  |

``` r
# Equal variances
leveneTest(volatile.acidity ~ quality_cat, data = red_hl)
```

    ## Levene's Test for Homogeneity of Variance (center = median)
    ##        Df F value    Pr(>F)    
    ## group   1  11.324 0.0008007 ***
    ##       822                      
    ## ---
    ## Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

**Choosing the test:** Shapiro-Wilk rejects normality in both groups (p \< 0.0001), and Levene’s test shows unequal variances (F = 11.32, p = 0.0008). The boxplot also shows a right tail of high-acidity outliers in the Low group. So we use the **Wilcoxon rank-sum test** as the primary test. The Welch t-test is shown as a robustness check; with 640 and 184 wines, it is fairly robust to non-normality.

``` r
# alternative = "greater": tests whether Low has HIGHER volatile acidity than High
# (the first factor level, Low, is compared against the second, High)
wt <- wilcox.test(volatile.acidity ~ quality_cat, data = red_hl, alternative = "greater")
wt
```

    ## 
    ##  Wilcoxon rank sum test with continuity correction
    ## 
    ## data:  volatile.acidity by quality_cat
    ## W = 94818, p-value < 2.2e-16
    ## alternative hypothesis: true location shift is greater than 0

``` r
# Effect size: probability that a random Low red has higher volatile acidity than a random High red
n_groups <- table(red_hl$quality_cat)
prob_higher <- unname(wt$statistic) / (n_groups[["Low"]] * n_groups[["High"]])
prob_higher
```

    ## [1] 0.80518

``` r
t.test(volatile.acidity ~ quality_cat, data = red_hl, var.equal = FALSE)  # Welch, for comparison
```

    ## 
    ##  Welch Two Sample t-test
    ## 
    ## data:  volatile.acidity by quality_cat
    ## t = 14.701, df = 378.64, p-value < 2.2e-16
    ## alternative hypothesis: true difference in means between group Low and group High is not equal to 0
    ## 95 percent confidence interval:
    ##  0.1620406 0.2120796
    ## sample estimates:
    ##  mean in group Low mean in group High 
    ##          0.5929297          0.4058696

``` r
red_hl %>% group_by(quality_cat) %>%
  summarise(median_va = median(volatile.acidity), mean_va = mean(volatile.acidity)) %>%
  kable(digits = 3)
```

| quality_cat | median_va | mean_va |
|:------------|----------:|--------:|
| Low         |      0.59 |   0.593 |
| High        |      0.37 |   0.406 |

**Conclusion:** The one-sided Wilcoxon test is highly significant (W = 94,818, p \< 2.2e-16), so we **reject the null hypothesis**: low-quality red wines have higher volatile acidity than high-quality reds. The median is 0.59 g/dm³ for Low vs. 0.37 g/dm³ for High, about 60% higher. The Welch t-test agrees (mean difference ≈ 0.19 g/dm³, 95% CI \[0.16, 0.21\]). The effect is large: if you pick a random low-quality red and a random high-quality red, the low-quality one has higher volatile acidity about **81% of the time**.

**For the producer:** Volatile acidity is the clearest *flaw* signal for red wines. It mostly comes from acetic acid, which is linked to spoilage bacteria and oxygen exposure, so fermentation hygiene and limiting oxidation are likely the practical levers.

------------------------------------------------------------------------

### H3: Do sulphates matter differently for red vs. white?

This is the non-obvious angle. A single model for all wines could hide a driver that only matters for one type.

``` r
ggplot(wine, aes(x = factor(quality), y = sulphates, fill = type)) +
  geom_boxplot(outlier.alpha = 0.3) +
  scale_fill_manual(values = c(red = "#8B1A1A", white = "#E6C35C")) +
  labs(title = "Sulphates by Quality Score and Wine Type",
       x = "Quality score", y = "Sulphates (g/dm³)", fill = "Type") +
  theme_minimal()
```

<img src="README_files/figure-gfm/h3-plot-1.png" alt="" style="display: block; margin: auto;" />

``` r
# Spearman correlation within each type
ct_red   <- cor.test(red$sulphates,   red$quality,   method = "spearman", exact = FALSE)
ct_white <- cor.test(white$sulphates, white$quality, method = "spearman", exact = FALSE)
ct_red
```

    ## 
    ##  Spearman's rank correlation rho
    ## 
    ## data:  red$sulphates and red$quality
    ## S = 259114138, p-value < 2.2e-16
    ## alternative hypothesis: true rho is not equal to 0
    ## sample estimates:
    ##       rho 
    ## 0.3805814

``` r
ct_white
```

    ## 
    ##  Spearman's rank correlation rho
    ## 
    ## data:  white$sulphates and white$quality
    ## S = 9.989e+09, p-value = 0.02509
    ## alternative hypothesis: true rho is not equal to 0
    ## sample estimates:
    ##        rho 
    ## 0.03559245

``` r
# Are the two correlations significantly different? (Fisher z-test)
# Note: this is an approximation when applied to Spearman's rho
compare_cor <- function(r1, n1, r2, n2) {
  z <- (atanh(r1) - atanh(r2)) / sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
  c(z = z, p_value = 2 * pnorm(-abs(z)))
}
compare_cor(ct_red$estimate, nrow(red), ct_white$estimate, nrow(white))
```

    ##        z.rho  p_value.rho 
    ## 1.160397e+01 3.933799e-31

**Assumptions:** Spearman’s correlation needs only ordinal data and a monotonic relationship, with no normality requirement. The Fisher z-test assumes independent samples, which holds because red and white are different wines.

**Conclusion:** For red wines, sulphates have a moderate positive correlation with quality (ρ = 0.381, p \< 2.2e-16). For white wines, the correlation is technically significant (ρ = 0.036, p = 0.025) but practically negligible; with nearly 4,000 white wines, even a trivial correlation reaches significance. The Fisher z-test confirms that the two correlations are significantly different (z = 11.6, p ≈ 4e-31). The boxplot shows the same thing: median red sulphates rise from about 0.55 at quality 3 to about 0.74 at quality 7–8, while white medians stay flat around 0.45–0.48 at every score.

One caution: the red quality-5 group has many very high sulphate outliers (above 1.0 g/dm³), so more is not always better. The relationship is likely beneficial only up to a point.

**For the producer:** This is the main non-obvious finding. Sulphates are associated with quality in reds but not whites, so a one-size-fits-all chemical target across both lines would be misguided. For reds, sulphate levels (which support SO₂ preservation) are worth monitoring. For whites, effort is better spent elsewhere.

------------------------------------------------------------------------

### H4: Does the quality mix differ between red and white?

``` r
tab <- table(wine$type, wine$quality_cat)
tab
```

    ##        
    ##          Low Medium High
    ##   red    640    535  184
    ##   white 1348   1788  825

``` r
# Assumption: every expected cell count should be at least 5
chisq.test(tab)$expected
```

    ##        
    ##               Low   Medium     High
    ##   red    507.8368  593.413 257.7502
    ##   white 1480.1632 1729.587 751.2498

``` r
chi <- chisq.test(tab)
chi
```

    ## 
    ##  Pearson's Chi-squared test
    ## 
    ## data:  tab
    ## X-squared = 82.261, df = 2, p-value < 2.2e-16

``` r
# Effect size: Cramér's V (2x3 table, so min(r-1, c-1) = 1)
cramers_v <- sqrt(unname(chi$statistic) / sum(tab))
cramers_v
```

    ## [1] 0.1243485

``` r
# Proportions are easier to interpret than raw counts
prop.table(tab, margin = 1) %>% round(3)
```

    ##        
    ##           Low Medium  High
    ##   red   0.471  0.394 0.135
    ##   white 0.340  0.451 0.208

**Assumption check:** The smallest expected cell count is about 258, well above 5, so the chi-square test is valid.

**Conclusion:** The chi-square test is significant (χ² = 82.26, df = 2, p \< 2.2e-16), so the quality mix **differs** by type. Whites are more likely to be rated High (20.8% vs. 13.5% for reds), and reds are more likely to be rated Low (47.1% vs. 34.0%). However, the association is **weak** (Cramér’s V = 0.12). The large sample makes a modest difference highly significant. It’s also unclear whether tasters’ scales are comparable across types, so this shouldn’t be read as “white wines are better.”

------------------------------------------------------------------------

### H5 (Exploratory): Is density just alcohol in disguise?

Density often looks like a strong quality predictor. But alcohol is less dense than water, so density could simply reflect alcohol content.

``` r
ggplot(wine, aes(x = alcohol, y = density, color = type)) +
  geom_point(alpha = 0.3) +
  geom_smooth(method = "lm", se = FALSE) +
  scale_color_manual(values = c(red = "#8B1A1A", white = "#E6C35C")) +
  coord_cartesian(ylim = quantile(wine$density, c(0.005, 0.995))) +  # zoom past a few extreme outliers
  labs(title = "Density vs. Alcohol", x = "Alcohol (% vol)", y = "Density (g/cm³)") +
  theme_minimal()
```

<img src="README_files/figure-gfm/h5-1.png" alt="" style="display: block; margin: auto;" />

``` r
cor.test(wine$alcohol, wine$density, method = "spearman", exact = FALSE)
```

    ## 
    ##  Spearman's rank correlation rho
    ## 
    ## data:  wine$alcohol and wine$density
    ## S = 4.2247e+10, p-value < 2.2e-16
    ## alternative hypothesis: true rho is not equal to 0
    ## sample estimates:
    ##       rho 
    ## -0.683486

Alcohol and density are strongly negatively correlated (ρ = −0.68, p \< 2.2e-16). The scatter plot shows this within both types. The white wine slope is steeper, which fits whites’ much wider range of residual sugar, which also raises density. Reds sit higher at any given alcohol level.

This shows that density tracks alcohol, but not yet that density has *no extra link* to quality once alcohol is accounted for. To test that directly, we compute a partial Spearman correlation for white wines (where density’s correlation with quality was strongest): we rank the variables, remove the part of density and of quality that alcohol explains, and correlate what’s left.

``` r
# Partial Spearman correlation: density vs. quality, controlling for alcohol (white wines)
w <- white %>% mutate(across(c(density, alcohol, quality), rank))
res_density <- resid(lm(density ~ alcohol, data = w))
res_quality <- resid(lm(quality ~ alcohol, data = w))
pc <- cor.test(res_density, res_quality)  # Pearson on ranks = Spearman
pc
```

    ## 
    ##  Pearson's product-moment correlation
    ## 
    ## data:  res_density and res_quality
    ## t = 0.20549, df = 3959, p-value = 0.8372
    ## alternative hypothesis: true correlation is not equal to 0
    ## 95 percent confidence interval:
    ##  -0.02788072  0.03440595
    ## sample estimates:
    ##         cor 
    ## 0.003265782

``` r
# For comparison: density vs. quality in white wines WITHOUT controlling for alcohol
rho_before <- cor(white$density, white$quality, method = "spearman")
rho_before
```

    ## [1] -0.3829001

(The output says “Pearson” because we correlate the *ranked* residuals, which makes it a Spearman-type partial correlation.)

**Conclusion:** Before controlling for alcohol, density’s Spearman correlation with white wine quality is -0.38. After removing the effect of alcohol, it drops to 0.003 (95% CI \[-0.028, 0.034\], p = 0.84), which is essentially zero. So we **fail to reject** the null hypothesis of no partial correlation, which supports H5: density’s apparent link with quality is **entirely explained by alcohol**. Once you know a white wine’s alcohol content, its density tells you nothing extra about its quality.

**For the producer:** Density is not a useful target. It is a by-product of alcohol content, so the earlier density result is the alcohol result in disguise. Monitoring alcohol (and the grape ripeness behind it) covers it.

------------------------------------------------------------------------

## 5. Deployment: Summary of Findings

| Hypothesis | Test used | Result | Takeaway for producer |
|----|----|----|----|
| H1: Alcohol ↑ with quality | Kruskal-Wallis + Spearman | Significant: High \> Medium \> Low (medians ≈ 9.7 → 10.5 → 11.6%); ρ = 0.48 | Strongest, most consistent quality marker for both types; points to grape ripeness and fermentation |
| H2: Volatile acidity ↓ in good reds | Wilcoxon rank-sum | Significant: median 0.59 (Low) vs. 0.37 (High); Low higher ~81% of the time | Main flaw signal in reds; control oxidation and bacteria |
| H3: Sulphates differ by type | Spearman + Fisher z | Red ρ = 0.38 vs. white ρ = 0.04; difference significant (z = 11.6) | Matters for reds only, so set separate targets by wine type |
| H4: Quality mix differs by type | Chi-square | Significant but weak (V = 0.12): 20.8% of whites High vs. 13.5% of reds | Small difference; scores may not be comparable across types |
| H5: Density ≈ alcohol | Spearman + partial Spearman | ρ = −0.68 with alcohol; partial ρ with white quality = 0.003 (not significant) | Don’t target density; it’s alcohol in disguise |

**Key findings for the producer:**

- **Alcohol is the most reliable quality marker.** For both reds and whites, higher-rated wines have about 2 percentage points more alcohol than low-rated ones.
- **Reds and whites need different playbooks.** Sulphates and citric acid are linked to quality only in reds, and volatile acidity matters about twice as much in reds.
- **For reds, avoid volatile acidity.** It’s the clearest marker of a low-quality red.
- **Ignore density as a target.** Its apparent link to quality disappears completely once alcohol is accounted for.

**Limitations:**

- Correlation is not causation. These are observational lab measurements.
- All wines are Vinho Verde from one region, so results may not generalize to other wines.
- The quality score is subjective, and few wines are at the extremes.
- There’s no information on grape variety, price or winemaking process.
- About 18% of rows were exact duplicates and were dropped (see Data Preparation). If some were actually distinct wines with identical measurements, a small amount of real data was removed.

## References

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. *Decision Support Systems, 47*(4), 547–553.
- UCI Machine Learning Repository: Wine Quality Data Set. <https://archive.ics.uci.edu/dataset/186/wine+quality>
- Gawel, R., Van Sluyter, S., & Waters, E. J. (2007). The effects of ethanol and glycerol on the body and other sensory characteristics of Riesling wines. *Australian Journal of Grape and Wine Research, 13*(1), 38–45.
- Jordão, A. M., Vilela, A., & Cosme, F. (2015). From sugar of grape to alcohol of wine: Sensorial impact of alcohol in wine. *Beverages, 1*(4), 292–310.
- Penn State Extension. (2025). Volatile Acidity in Wine. <https://extension.psu.edu/volatile-acidity-in-wine>
