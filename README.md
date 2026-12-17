# Sectoral Concentration of Adaptation-Labeled Credit in the Green Finance Reported by the Ecuadorian Banking System

Analysis code of the article submitted to *Discover Environment*.

## Data

The data are public and are not redistributed here. Download the seven semiannual files (June 2023 to June 2026) from the Green Finance (Finanzas Verdes) database of the Superintendencia de Bancos del Ecuador:

https://www.superbancos.gob.ec/estadisticas/portalestudios/finanzas-verdes/

Append the files, without modifying any field, into one workbook named `DFV.xlsx`, with a single sheet named `Hoja1` and the 16 original column headers (13,332 rows). Place it next to `green_finance_analysis.py`. To include later reports, append them to the same sheet.

## Run

Python 3.12 or 3.13:

    python -m pip install -r requirements.txt
    python green_finance_analysis.py

The script takes a few minutes and writes to `results/`:

- `tables.xlsx`: Tables 1 to 6, A1 and B1 to B10, plus other figures quoted in the text (sheet `Key numbers`).
- `figures/`: Figures 1 to 5 and B1 at 600 dpi.

All resampling and validation procedures use the seed 20260827. CatBoost results can vary slightly with the number of processor threads. The models are descriptive and are not interpreted causally.
