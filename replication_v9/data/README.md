# Input files

The input files are not redistributed in this repository. `CHECKSUMS.txt` lists the names and the SHA-256 values of the versions used in the paper. `sh code/verify_data.sh` compares the files in this folder with the list. Another version of a file only gives a warning, but numbers will differ.

| File | Source | Licence |
|---|---|---|
| `[all_countries]_[all_factors]_[monthly]_[vw_cap]_[factor].zip` | Global Factor Data (Jensen, Kelly and Pedersen 2023), <https://jkpfactors.com>: all factors, all countries, monthly, capped value weights, file of 14 April 2026 | CC BY-NC 4.0 |
| `[all_countries]_[mkt]_[monthly]_[vw_cap]_[factor].zip` | The same source: market, all countries | CC BY-NC 4.0 |
| `jpn.parquet`, `GB_x.parquet`, `GB_y.parquet`, `CA_x.parquet`, `CA_y.parquet` | The same source: country files for Japan, the UK and Canada, factors (`x`) and market (`y`) as tables of month by series | CC BY-NC 4.0 |
| `PredictorLSretWide.parquet` | Open Source Asset Pricing (Chen and Zimmermann 2022), <https://www.openassetpricing.com>, release of October 2026 | CC BY 4.0 |
| `french.zip`, `japan.zip`, `12_Industry_Portfolios_CSV.zip` | Kenneth R. French Data Library: US factors, Japanese factors, 12 industry portfolios | See the Data Library |
| `industries_2017_vintage.csv`, `v3_reference.csv` | Output of earlier versions of the project | |

The full replication archive of the paper holds all of these files.
