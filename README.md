# Credit grades and two order restrictions

The analysis compares the minimax prices of nested alerts across error costs, increasing alerts across grades, and their combination. Each price is relative to the optimum for a given cost at the same two class means and tail frequencies. The increment is the joint price less the larger separate price. Its unit is a percentage point of normalised excess error probability. It has no currency interpretation.

## Running the analysis

Use Python with NumPy, SciPy, pandas, scikit-learn and Matplotlib, and a base R installation exposing Rscript. Python must provide hashlib.file_digest. Keep assertions enabled. This command downloads missing source archives and performs the analysis and checks in a fresh output folder.

~~~sh
python -B run_credit.py --raw inputs --out run --download
~~~

The two compressed files total about 55 MB. To run offline, save the two original ZIP files under the names below in the inputs folder and omit the download option. Use `--rscript` with a full path if necessary. Use a fresh destination after a failed run. The program never uploads data. Keep inputs and generated files private.

- [Indonesia Lending Fintech Dataset](https://data.mendeley.com/datasets/bsgrrzxsnp/2), Yusuf Priyo Anggodo, Mendeley Data, [DOI](https://doi.org/10.17632/bsgrrzxsnp.2). Use `indonesia.zip`.
- [Anonymized data about loan repayment and borrowers](https://data.mendeley.com/datasets/fr99jcnkxg/2), Dariusz Wierzba, Paweł Ziemba and Jarosław Becker, Mendeley Data, [DOI](https://doi.org/10.17632/fr99jcnkxg.2). Use `cooperative.zip`.

Both deposits specify [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The identifiers specify the exact data releases. Derived quantities include grades and class counts. The programme verifies the original archives and their CSV members. No source data, fitted models, identifiers, manuscript or provider credentials are included. Data licences apply to the corresponding deposits.

## Methods and outputs

The driver proceeds sequentially with per-command timeouts. The file `checksums.json` specifies reference source and output digests. A changed development rule stops the run before opening assessment labels. Platform, line endings, numerical libraries, locale and fonts can affect exact recovery. Investigate discrepancies before comparing results.

- `credit/synthetic.py` checks a theoretical normal-score design. `fit.py` and `restricted.py` use only training and calibration labels. `audit_design.py` and `check_math.py` test the formulas and optimisation on known cases.
- `cohorts.py` applies the two study splits. `assess.py` checks the fitted rules before reading assessment labels. `geometry.py`, `prices.py` and `extended.py` implement the exact signs, prices and full seven-cell linear programmes. The extension is separate from the initial eligibility criterion.
- `stability.py`, `post.py`, `months.py`, `witness.py` and `mixture.py` calculate uncertainty diagnostics, conditional bounds for zero and rational mixture intervals. `perturb.py` checks hypothetical grade replacements.
- The two base R files in `audit` reconstruct the non-tree grades and enumerate feasible changes. `reconcile.py` and `crosscheck.py` compare results. `manual.py` traverses the fitted trees using a second data reader. `exhibits.py` generates tables and a plot.

Read the table with a case-sensitive CSV reader. Uppercase P and Q count class members. Lowercase p and q are their tail frequencies.

~~~python
import pandas as pd
results = pd.read_csv("run/09_Results/post/all_results.csv")
example = results.query("archive == 'indonesia' and grade == 'limited_fixed_count'")
print(example[["period", "P", "Q", "registered_case", "I_pp"]])
~~~

The primary Indonesian rule is targeted with period all. An outside case remains ineligible under the initial criterion even if a later extension applies. The limited fields were added after validation. The two-month observation is exploratory. Windows overlap and borrower independence and feature timing are unknown. No country is inferred from field names for the auxiliary cash loans.

Find exact brackets in `run/09_Results/mixture/certified.json`, hypothetical edits in `run/09_Results/perturb/edits.json` and graphics under `run/11_Figures/portfolios`. The log `run/logs/credit_run.json` records commands, seeds, software and durations. Agreement checks computation. It cannot establish generalisability, information timing or operational benefit.
