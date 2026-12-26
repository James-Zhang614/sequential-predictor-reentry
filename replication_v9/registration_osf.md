# Text for a public registration (OSF), prospective test

This text is ready to be pasted into the form "OSF Preregistration" at osf.io. Creating the account, choosing the visibility and submitting the form are decisions
of the author. Attach plan3.txt, plan3.sha256, plan3.sha256.ots and the archive of the program files. Nothing below has been submitted anywhere.

## Title
When should dropped predictors return to market forecasts? A prospective test on international stock market data from January 2026

## Contributors
Wencheng Zhang (UC San Diego) conducted the research independently and wrote the manuscript. AI tools helped verify the derivations, code and experimental results and assisted with typesetting.

## Description
A rolling Lasso forecasts monthly market excess returns from factor portfolios of the same country. Predictors that the Lasso has dropped in the last six months
propose a correction to its forecast. The study asks whether this correction has improved the forecasts since January 2026. The design was developed on four markets and
applied, with frozen plans, to nineteen developed and nineteen emerging markets with data to December 2025. This registration covers later months only.

## Hypotheses
Pooled portfolio of all eligible markets, error probability 5% for each question, valid at every date of inspection:
- H1. The correction has been useful in at least one month since January 2026 (the claim "never useful" is rejected; the gate opens).
- H2. Full exposure to the correction has not lowered the risk of the portfolio on average since January 2026 (upper bound for the average alignment at most 1/2).
- H3. Some positive exposure has lowered the risk of the portfolio on average since January 2026 (lower bound for the average alignment above 0).
Prediction from the earlier record: no opening, a yes to H2 around 2030, no yes to H3.

## Study type and design
Observational study of public data. No blinding, no randomisation, no manipulated variables. One time series of monthly evidence, pooled over countries.

## Existing data
"Registration prior to accessing the data." The source is Global Factor Data (jkpfactors.com). On 23 December 2026 its web site stated that all data end in
December 2025. Returns of the same markets for 2026 exist in other databases. The author has not analysed them for this purpose. US returns to October 2026 from the
Kenneth French library were used in the paper for one US index and twelve US industries. Those analyses are not part of this test, but the
United States is one of its roughly forty markets.

## Data collection procedures
The two files "all countries, all factors, monthly, capped value weights" and "all countries, market, monthly, capped value weights" are downloaded after each
release that extends the data. A market is included in month t if and only if its last 120 monthly returns are complete and at least 100 factor portfolios are observed on
each of the last 121 dates, the latest included.

## Sample size, rationale and stopping rule
All eligible markets and months from January 2026. The portfolio gathered 17 units of information a year in 2021 to 2025, with a range of 9 to 35. About 70 units are needed
to answer H2 if the correction is useless, that is, roughly four years. The bounds hold at all dates at once, so the analysis can be repeated after every release. The test ends
when H2 or H3 is answered with yes, or with the data for December 2035.

## Variables
Outcome: monthly market excess return in US dollars, in percent. Baseline forecast: Lasso on standardised factor returns, 120-month window, penalty chosen among
.06, .10, .16, .22, .30 by the squared error of the last 60 forecasts with known outcome. Correction: ridge regression (penalty 12) of the baseline residuals on the predictors
selected in the last six months and dropped today. Portfolio weights: correction divided by the variance estimate of the market. Variance of the portfolio: the largest of its
12-month variance, its 120-month variance and the value implied by shrunk correlations.

## Statistical models and inference criteria
H1: symmetric and variance ledgers (bets 1/8, 1/4, 1/2, 1, damped; envelope 1.5), both must reach 20. H2 and H3: time-uniform bounds for the information-weighted
average alignment, eight bets, centre 1/4, envelope 1.5, 5% for each bound. Assumptions: for H1, forecast errors that are conditionally symmetric or a variance that does
not exceed 1.5 times the estimate; for H2 and H3, an average second moment that does not exceed 1.5 times the estimate.

## Data exclusion and missing data
None beyond the entry condition. Predictors with a gap in the window are left out for that month. Nothing is imputed.

## Exploratory analyses
Half exposure, claims about every month, the average market, the common and the relative part of the corrections, and the Lasso as a correction to the historical mean.

## Other
The complete output is published after every release, whatever it says. Program: prospective.py with its modules; hashes in plan3.sha256.
