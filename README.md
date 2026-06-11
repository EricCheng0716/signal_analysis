# signal_analysis

---

## Description
A two-stage pipeline for auditing, cleaning, and evaluating the proprietary signal dataset provided by an external research vendor. The pipeline identifies and remediates data quality issues in the raw feed, then runs a rigorous statistical analysis of the signal's forecasting effectiveness against a broad market ETF.

## Need to Know
Requires Python 3.11+ and Poetry.

Place the raw vendor file at src/raw_data/Sample Dataset.xlsx, then run: `main.py`

The program will audit, clean and analyze the signal's effectiveness. Intermediate steps will be generated to `output` folder.
Findings of the analysis will present in the terminal.

## Python
3.11.9

## Version
1.0.0