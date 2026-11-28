# Dataset source and attribution

## Source

- **Name:** UCI Bank Marketing Dataset (full bank marketing dataset)
- **Provider:** UCI Machine Learning Repository
- **Page:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Direct archive:** https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
- **Local file:** `data/raw/bank-full.csv` (45,211 rows from `bank.zip` inside the archive)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated by the UCI repository for this dataset.
- **Citation:** Moro, S., Cortez, P. and Laureano, R. (2014). Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology. *Proceedings of the European Simulation and Modelling Conference*, 117–121.

## Task

Predict whether a bank client subscribes to a term deposit.

- **Target:** `y` — `yes` (1) or `no` (0).
- This is a **binary classification** problem with class imbalance (the positive class is a minority), so accuracy alone is misleading.

## Feature meanings

| Feature | Meaning |
|---|---|
| `age` | Client age (numeric) |
| `job` | Occupation category |
| `marital` | Marital status |
| `education` | Education level |
| `default` | Whether the client has credit in default |
| `balance` | Average yearly balance in euros |
| `housing` | Whether the client has a housing loan |
| `loan` | Whether the client has a personal loan |
| `contact` | Contact communication type |
| `day` | Last contact day of the month |
| `month` | Last contact month |
| `duration` | Last contact duration in seconds |
| `campaign` | Number of contacts performed during this campaign |
| `pdays` | Days since the client was last contacted (-1 means never contacted) |
| `previous` | Number of contacts before this campaign |
| `poutcome` | Outcome of the previous marketing campaign |

## Privacy and leakage notes

- The dataset contains no names, emails, phone numbers or account identifiers.
- It does contain demographic attributes (age, marital status, education); these are part of the public research dataset and are used only for modelling demonstration.
- **`duration` is deliberately dropped.** Call duration is known only after the call ends, so using it to decide whom to call would leak post-outcome information and inflate performance unrealistically.
- No personal CV, customer data or secrets are stored in this project.

## Reproducibility

The raw CSV is committed locally in `data/raw/bank-full.csv`. Running `python src/train.py` recreates all processed artifacts with fixed seeds.
