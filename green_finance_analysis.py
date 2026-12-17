import math
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from catboost import CatBoostClassifier, Pool
from scipy.special import expit
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as Curve

SEED = 20260827
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "DFV.xlsx" if (ROOT / "DFV.xlsx").exists() else ROOT.parent / "DFV.xlsx"
OUTPUT = ROOT / "results"
FIGURES = OUTPUT / "figures"

COLUMNS = {
    "Fecha Reporte": "report_date",
    "Fecha concesión del crédito": "credit_date",
    "Sistema": "system",
    "Peer Group": "peer_group",
    "Institución": "institution",
    "Tipo de origen de los recursos": "funding_origin",
    "Modalidad de pago de los recursos": "payment_mode",
    "Tipo de crédito": "credit_type",
    "Clase": "borrower_class",
    "Género": "gender",
    "Valor de la operación": "operation_value",
    "Valor de la operación destinado a mitigación": "mitigation",
    "Valor de la operación destinado por adaptación": "adaptation",
    "Provincias": "province",
    "Sector de la  NDC/ENCC": "sector",
    "Subsector": "subsector",
}
DATES = ["report_date", "credit_date"]
MONEY = ["operation_value", "mitigation", "adaptation"]

FOOD = "Soberanía alimentaria, agricultura, ganadería, acuacultura y pesca"
ENERGY = "Energía"
WASTE = "Manejo de desechos sólidos y líquidos (Residuos)"
LAND = "Uso del Suelo, Cambio de Uso del Suelo y Silvicultura"
FISHING = "Pesca"
DOMESTIC = "Nacional Privado - Recursos de la banca privada"
MULTILATERAL = "Multilateral Internacional"

LABELS = {
    FOOD: "Food-related sector",
    ENERGY: "Energy",
    WASTE: "Waste management",
    LAND: "Land use and forestry",
    "Procesos Industriales": "Industrial processes",
    "Patrimonio Hídrico": "Water resources",
    "Asentamientos Humanos": "Human settlements",
    "Transversal": "Cross-cutting",
    DOMESTIC: "Domestic private bank resources",
    MULTILATERAL: "International multilateral",
    "Bilateral Internacional": "International bilateral",
    "Nacional Público - Recursos de bancos públicos nacionales": "Domestic public banks",
    "Nacional Privado - Empresas privadas (obligaciones / titularizaciones)": "Domestic private obligations",
}

REGRESSORS = ["funding_origin", "credit_type", "borrower_class", "peer_group", "sector", "report_period"]
NONTAXONOMIC = ["funding_origin", "credit_type", "borrower_class", "peer_group", "report_period"]
CONTRASTS = [
    ("sector", FOOD, ENERGY),
    ("sector", WASTE, ENERGY),
    ("sector", LAND, ENERGY),
    ("funding_origin", MULTILATERAL, DOMESTIC),
    ("operation_value", "75th percentile", "25th percentile"),
]
PREDICTORS = {
    "Full": ["funding_origin", "payment_mode", "credit_type", "borrower_class", "gender", "peer_group",
             "sector", "subsector", "report_period"],
    "Aligned with regression": REGRESSORS,
    "Non-taxonomic": ["funding_origin", "payment_mode", "credit_type", "borrower_class", "gender", "peer_group",
                      "report_period"],
}

BLUE, ORANGE, NAVY, GREY = "#2E86AB", "#D97706", "#17324D", "#5B6573"
WIDTH = 6.45


def label(value):
    return LABELS.get(value, str(value))


def clean_text(value):
    if pd.isna(value):
        return np.nan
    return re.sub(r"\s+", " ", str(value)).strip() or np.nan


def parse_date(series):
    number = pd.to_numeric(series, errors="coerce")
    from_number = pd.to_datetime(number, unit="D", origin="1899-12-30", errors="coerce")
    return from_number.fillna(pd.to_datetime(series.where(number.isna()), errors="coerce"))


def add_shares(frame):
    frame = frame.copy()
    frame["climate"] = frame["mitigation"].fillna(0) + frame["adaptation"].fillna(0)
    frame["adaptation_share"] = np.where(frame["climate"] > 0, frame["adaptation"] / frame["climate"], np.nan)
    frame["any_adaptation"] = (frame["adaptation"] > 0).astype(int)
    return frame


def load_data():
    raw = pd.read_excel(SOURCE, sheet_name="Hoja1")
    if list(raw.columns) != list(COLUMNS):
        raise ValueError("The workbook does not have the 16 expected columns")
    raw = raw.rename(columns=COLUMNS)
    for column in raw.columns:
        if column in DATES:
            raw[column] = parse_date(raw[column])
        elif column in MONEY:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
        else:
            raw[column] = raw[column].map(clean_text)

    snapshot = raw.drop_duplicates().sort_values(DATES, kind="stable")
    key = [c for c in raw.columns if c != "report_date"]
    operations = snapshot.drop_duplicates(key).reset_index(drop=True)
    snapshot = snapshot.reset_index(drop=True)

    frames = []
    for frame in (snapshot, operations):
        frame = add_shares(frame)
        frame["log_value"] = np.log1p(frame["operation_value"].clip(lower=0))
        frame["report_period"] = frame["report_date"].dt.strftime("%Y-%m-%d")
        start = frame["report_date"] - pd.DateOffset(months=6)
        frame["in_semester"] = (frame["credit_date"] > start) & (frame["credit_date"] <= frame["report_date"])
        frames.append(frame)
    return raw, frames[0], frames[1]


def mixed_operations(frame):
    mixed = (frame["mitigation"] > 0) & (frame["adaptation"] > 0)
    even = mixed & np.isclose(frame["mitigation"], frame["adaptation"], rtol=1e-9, atol=0.01)
    return mixed, even


def assign_to_dominant(frame):
    mixed, _ = mixed_operations(frame)
    result = frame.copy()
    for main, other in (("adaptation", "mitigation"), ("mitigation", "adaptation")):
        rows = mixed & (frame[main] > frame[other] + 0.01)
        result.loc[rows, main] = frame.loc[rows, "climate"]
        result.loc[rows, other] = 0.0
    return add_shares(result)


def concentration(frame, dimension, amount):
    totals = frame.groupby(dimension, dropna=False)[amount].sum().sort_values(ascending=False)
    totals = totals[totals > 0]
    shares = totals / totals.sum()
    entropy = float(-(shares * np.log(shares)).sum())
    categories = len(shares)
    hhi = float((shares ** 2).sum())
    return {
        "hhi": hhi,
        "normalized_hhi": (hhi - 1 / categories) / (1 - 1 / categories) if categories > 1 else np.nan,
        "normalized_entropy": entropy / math.log(categories) if categories > 1 else 0.0,
        "effective_number": math.exp(entropy),
        "categories": categories,
        "top": shares.index[0],
        "top_share": float(shares.iloc[0]),
    }


def summarize(frame, name):
    row = {"Sample": name, "Operations": len(frame),
           "Adaptation share": frame["adaptation"].sum() / frame["climate"].sum()}
    for dimension in ("sector", "subsector"):
        adaptation = concentration(frame, dimension, "adaptation")
        mitigation = concentration(frame, dimension, "mitigation")
        row[f"Adaptation {dimension} HHI"] = adaptation["hhi"]
        row[f"Mitigation {dimension} HHI"] = mitigation["hhi"]
        row[f"{dimension.capitalize()} gap"] = adaptation["hhi"] - mitigation["hhi"]
    return row


def bank_weights(banks, dimension, replicates=2000):
    rng = np.random.default_rng(SEED + 777 + len(dimension))
    draws = [rng.choice(banks, size=len(banks), replace=True) for _ in range(replicates)]
    return np.array([[np.sum(draw == bank) for bank in banks] for draw in draws], dtype=float)


def weighted_gaps(weights, adaptation, mitigation):
    def indices(amounts):
        totals = weights @ amounts
        shares = np.divide(totals, totals.sum(axis=1, keepdims=True),
                           out=np.full_like(totals, np.nan), where=totals.sum(axis=1, keepdims=True) > 0)
        logs = np.log(shares, out=np.zeros_like(shares), where=shares > 0)
        used = (shares > 0).sum(axis=1)
        entropy = -(shares * logs).sum(axis=1) / np.where(used > 1, np.log(np.maximum(used, 2)), 1)
        return (shares ** 2).sum(axis=1), entropy

    hhi_a, entropy_a = indices(adaptation)
    hhi_m, entropy_m = indices(mitigation)
    return hhi_a - hhi_m, entropy_a - entropy_m


def corrected_interval(point, draws, jackknife):
    draws = draws[np.isfinite(draws)]
    below = (np.sum(draws < point) + 0.5 * np.sum(draws == point)) / len(draws)
    z0 = norm.ppf(np.clip(below, 1e-6, 1 - 1e-6))
    deviation = jackknife.mean() - jackknife
    acceleration = (deviation ** 3).sum() / (6 * (deviation ** 2).sum() ** 1.5)
    levels = [norm.cdf(z0 + (z0 + z) / (1 - acceleration * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    low, high = np.quantile(draws, [0.025, 0.975])
    bca_low, bca_high = np.quantile(draws, levels)
    return {"Gap": point, "Bias": draws.mean() - point, "Standard error": draws.std(ddof=1),
            "Low": low, "High": high, "BCa low": bca_low, "BCa high": bca_high}


def bank_bootstrap(frame, dimension, banks):
    def amounts(column):
        table = frame.pivot_table(index="institution", columns=dimension, values=column, aggfunc="sum", fill_value=0.0)
        return table.reindex(index=banks, fill_value=0.0)

    adaptation, mitigation = amounts("adaptation"), amounts("mitigation")
    categories = adaptation.columns.union(mitigation.columns)
    adaptation = adaptation.reindex(columns=categories, fill_value=0.0).to_numpy()
    mitigation = mitigation.reindex(columns=categories, fill_value=0.0).to_numpy()
    hhi, entropy = weighted_gaps(bank_weights(banks, dimension), adaptation, mitigation)
    point_hhi, point_entropy = weighted_gaps(np.ones((1, len(banks))), adaptation, mitigation)
    jackknife = weighted_gaps(1 - np.eye(len(banks)), adaptation, mitigation)[0]
    result = corrected_interval(point_hhi[0], hhi, jackknife[np.isfinite(jackknife)])
    entropy_low, entropy_high = np.nanquantile(entropy, [0.025, 0.975])
    result.update({"Entropy gap": point_entropy[0], "Entropy low": entropy_low, "Entropy high": entropy_high})
    return result


def operation_bootstrap(frame, dimension, replicates=2000):
    codes, categories = pd.factorize(frame[dimension].fillna("Missing"), sort=True)
    adaptation = frame["adaptation"].fillna(0).to_numpy()
    mitigation = frame["mitigation"].fillna(0).to_numpy()
    n = len(frame)

    def gap(rows):
        a = np.bincount(codes[rows], weights=adaptation[rows], minlength=len(categories))
        m = np.bincount(codes[rows], weights=mitigation[rows], minlength=len(categories))
        return ((a / a.sum()) ** 2).sum() - ((m / m.sum()) ** 2).sum()

    rng = np.random.default_rng(SEED + sum(map(ord, dimension)))
    draws = np.array([gap(rng.integers(0, n, size=n)) for _ in range(replicates)])
    order = rng.permutation(n)
    jackknife = np.array([gap(np.setdiff1d(order, block, assume_unique=True)) for block in np.array_split(order, 100)])
    return corrected_interval(gap(np.arange(n)), draws, jackknife)


def sample_tables(raw, snapshot, operations):
    construction = pd.DataFrame([
        ("Source workbook rows", len(raw)),
        ("Exact duplicate rows removed", len(raw) - len(snapshot)),
        ("Exact-deduplicated snapshot rows", len(snapshot)),
        ("Repeated snapshots collapsed", len(snapshot) - len(operations)),
        ("Conservative unique operations", len(operations)),
        ("Operations with no identified climate amount", (operations["climate"] == 0).sum()),
        ("Operations with positive climate amount", (operations["climate"] > 0).sum()),
        ("Negative monetary records", (raw[MONEY] < 0).any(axis=1).sum()),
        ("Climate amount above operation value",
         (raw["mitigation"].fillna(0) + raw["adaptation"].fillna(0) > raw["operation_value"] + 1e-6).sum()),
    ], columns=["Stage", "Records"])

    mixed, _ = mixed_operations(operations)
    profile = np.select(
        [mixed, operations["adaptation"] > 0, operations["mitigation"] > 0],
        ["Mixed mitigation-adaptation", "Adaptation only", "Mitigation only"], "No identified climate amount")
    profiles = operations.groupby(profile).agg(Operations=("climate", "size"), Climate=("climate", "sum"))
    profiles["Operation share"] = profiles["Operations"] / len(operations)
    profiles["Amount share"] = profiles["Climate"] / profiles["Climate"].sum()

    support = operations.groupby("sector").agg(
        Operations=("climate", "size"),
        Mitigation=("mitigation", lambda v: v.sum() / 1e6),
        Adaptation=("adaptation", lambda v: v.sum() / 1e6),
        With_adaptation=("adaptation", lambda v: (v > 0).sum()),
        With_mitigation=("mitigation", lambda v: (v > 0).sum()),
    ).rename(index=label)

    by_report = snapshot.groupby("report_date")
    lag = (snapshot["report_date"] - snapshot["credit_date"]).dt.days
    in_semester = snapshot[snapshot["in_semester"]].groupby("report_date")["climate"].sum()
    reports = pd.DataFrame({
        "Records": by_report.size(),
        "Institutions": by_report["institution"].nunique(),
        "Earliest origination": by_report["credit_date"].min().dt.strftime("%d %b %Y"),
        "Records originated in the semester": by_report["in_semester"].mean(),
        "Amount originated in the semester": in_semester / by_report["climate"].sum(),
        "Median days to report": lag.groupby(snapshot["report_date"]).median(),
        "Province reported": raw["province"].notna().groupby(raw["report_date"]).mean(),
    })
    reports.index = reports.index.strftime("%b %Y")
    return construction, profiles.reset_index(names="Profile"), support.reset_index(), reports.reset_index()


def reporting_dynamics(frame):
    table = frame.groupby("report_date")[["mitigation", "adaptation"]].sum() / 1e6
    table["total"] = table.sum(axis=1)
    table["share"] = table["adaptation"] / table["total"] * 100
    table["change"] = table["share"].diff()
    table["dilution"] = (table["total"].diff() > 0) & (table["change"] < 0)
    table.insert(0, "records", frame.groupby("report_date").size())
    table.insert(1, "institutions", frame.groupby("report_date")["institution"].nunique())
    return table


def banks_in_every_report(snapshot):
    reports = snapshot.groupby("institution")["report_date"].nunique()
    return reports.index[reports == snapshot["report_date"].nunique()]


def dynamics_table(snapshot):
    every = reporting_dynamics(snapshot)
    stable = reporting_dynamics(snapshot[snapshot["institution"].isin(banks_in_every_report(snapshot))])
    table = every.join(stable[["share", "change", "dilution"]].add_suffix("_seven_banks"))
    table.index = table.index.strftime("%b %Y")
    return table.reset_index(), stable


def shift_share(snapshot):
    dates = sorted(snapshot["report_date"].unique())
    rows = []
    for before, after in zip(dates[:-1], dates[1:]):
        row = {"Transition": f"{before:%b %Y} to {after:%b %Y}"}
        for dimension in ("sector", "institution"):
            tables = [snapshot[snapshot["report_date"] == date].groupby(dimension)[["mitigation", "adaptation"]].sum()
                      for date in (before, after)]
            index = tables[0].index.union(tables[1].index)
            tables = [t.reindex(index, fill_value=0.0) for t in tables]
            totals = [t.sum(axis=1) for t in tables]
            w0, w1 = (t / t.sum() for t in totals)
            a0, a1 = ((t["adaptation"] / s).where(s > 0) for t, s in zip(tables, totals))
            a0, a1 = a0.fillna(a1).fillna(0), a1.fillna(a0).fillna(0)
            contribution = (w1 * a1 - w0 * a0) * 100
            row["Change in adaptation share"] = contribution.sum()
            row[f"{dimension.capitalize()}: compositional"] = ((w1 - w0) * (a0 + a1) / 2).sum() * 100
            row[f"{dimension.capitalize()}: within"] = ((w0 + w1) / 2 * (a1 - a0)).sum() * 100
        row["Largest negative institution"] = contribution.idxmin()
        row["Largest negative contribution"] = contribution.min()
        rows.append(row)
    return pd.DataFrame(rows)


def concentration_tables(operations, banks):
    gaps, rows = {}, []
    for dimension in ("sector", "subsector", "institution", "funding_origin"):
        adaptation = concentration(operations, dimension, "adaptation")
        mitigation = concentration(operations, dimension, "mitigation")
        by_operation = operation_bootstrap(operations, dimension)
        by_bank = bank_bootstrap(operations, dimension, banks) if dimension != "institution" else {}
        gaps[dimension, "Institution"] = by_bank
        gaps[dimension, "Operation"] = by_operation
        rows.append({
            "Dimension": dimension, "Mitigation HHI": mitigation["hhi"], "Adaptation HHI": adaptation["hhi"],
            "Difference": by_operation["Gap"], "Operation low": by_operation["Low"],
            "Operation high": by_operation["High"], "Institution low": by_bank.get("Low"),
            "Institution high": by_bank.get("High"), "Leading adaptation category": label(adaptation["top"]),
            "Leading share": adaptation["top_share"], "Adaptation normalized HHI": adaptation["normalized_hhi"],
            "Mitigation normalized HHI": mitigation["normalized_hhi"],
            "Adaptation effective number": adaptation["effective_number"],
            "Mitigation effective number": mitigation["effective_number"],
            "Entropy gap": by_bank.get("Entropy gap"), "Entropy low": by_bank.get("Entropy low"),
            "Entropy high": by_bank.get("Entropy high"),
        })
    bias = pd.DataFrame([{"Dimension": d, "Resampling unit": unit, **result}
                         for (d, unit), result in gaps.items() if result])
    return pd.DataFrame(rows), bias


def relabel(operations, rows, adaptation_share):
    frame = operations.copy()
    frame.loc[rows, "adaptation"] = operations.loc[rows, "climate"] * adaptation_share
    frame.loc[rows, "mitigation"] = operations.loc[rows, "climate"] * (1 - adaptation_share)
    return add_shares(frame)


def sensitivity_table(snapshot, operations, banks):
    fishing = operations["subsector"] == FISHING
    mixed, even = mixed_operations(operations)
    by_climate = operations.sort_values("climate", ascending=False).index
    by_adaptation = operations[operations["adaptation"] > 0].sort_values("adaptation", ascending=False).index
    positive = (operations["climate"] > 0).sum()

    samples = {
        "Baseline": operations,
        "Excluding 2021-2022 originations": operations[operations["credit_date"] >= "2023-01-01"],
        "Only operations originated within the semester": operations[operations["in_semester"]],
        "Excluding top 1% by climate amount": operations.drop(by_climate[:math.ceil(0.01 * positive)]),
        "Excluding top 5% by climate amount": operations.drop(by_climate[:math.ceil(0.05 * positive)]),
        "Excluding top 1% of adaptation operations":
            operations.drop(by_adaptation[:math.ceil(0.01 * len(by_adaptation))]),
        "Excluding top 5% of adaptation operations":
            operations.drop(by_adaptation[:math.ceil(0.05 * len(by_adaptation))]),
        "Mixed operations excluded": operations[~mixed],
        "Mixed operations assigned to dominant purpose": assign_to_dominant(operations),
        "Even splits treated as unclassified": operations[~even],
        "Fishing classified as adaptation in every bank": relabel(operations, fishing, 1.0),
        "Fishing split evenly": relabel(operations, fishing, 0.5),
        "Fishing classified as mitigation": relabel(operations, fishing, 0.0),
        "Fishing excluded": operations[~fishing],
        "Fishing and even splits excluded": operations[~fishing & ~even],
    }
    rows = []
    for name, frame in samples.items():
        row = summarize(frame, name)
        for dimension in ("sector", "subsector"):
            result = bank_bootstrap(frame, dimension, banks)
            row[f"{dimension.capitalize()} low"], row[f"{dimension.capitalize()} high"] = result["Low"], result["High"]
        rows.append(row)

    loan = ["institution", "credit_date", "operation_value"]
    keys = {
        "No collapse across dates": (None, None),
        "Loan attributes and climate amounts":
            (loan + ["credit_type", "borrower_class", "sector", "subsector", "mitigation", "adaptation"], "first"),
        "Loan attributes, latest report kept": (loan + ["credit_type", "borrower_class"], "last"),
        "Institution, date and value": (loan, "last"),
    }
    for name, (key, keep) in keys.items():
        frame = snapshot if key is None else snapshot.drop_duplicates(key, keep=keep)
        rows.append(summarize(frame, f"Key: {name}"))
    return pd.DataFrame(rows)


def leave_one_out(operations):
    rows = []
    for bank in sorted(operations["institution"].unique()):
        own = operations["institution"] == bank
        rest = operations[~own]
        row = summarize(rest, bank)
        row["Adaptation removed (USD million)"] = operations.loc[own, "adaptation"].sum() / 1e6
        row["Fishing share of adaptation"] = (rest.loc[rest["subsector"] == FISHING, "adaptation"].sum()
                                              / rest["adaptation"].sum())
        rows.append(row)
    table = pd.DataFrame(rows).rename(columns={"Sample": "Institution excluded"})
    return table.sort_values("Adaptation removed (USD million)", ascending=False)


def model_sample(operations):
    data = operations[operations["climate"] > 0].copy()
    for column in REGRESSORS + ["institution", "subsector", "payment_mode", "gender"]:
        data[column] = data[column].fillna("Missing").astype(str)
    return data.reset_index(drop=True)


def fit_ridge_logit(x, y, alpha=1.0, weights=None, start=None):
    weights = np.ones(len(y)) if weights is None else weights
    penalty = np.full(x.shape[1], alpha)
    penalty[0] = 0.0
    if start is None:
        start = np.zeros(x.shape[1])
        start[0] = np.log(y.mean() / (1 - y.mean()))

    def loss(beta):
        eta = x @ beta
        return weights @ (np.logaddexp(0, eta) - y * eta) + 0.5 * penalty @ beta ** 2

    beta, current = start, loss(start)
    for _ in range(100):
        mu = expit(x @ beta)
        gradient = x.T @ (weights * (mu - y)) + penalty * beta
        hessian = (x * (weights * mu * (1 - mu))[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while loss(beta - size * step) > current and size > 1e-8:
            size /= 2
        beta = beta - size * step
        current = loss(beta)
        if gradient @ step < 1e-10:
            break
    return beta


def adjusted_contrasts(data, alpha=1.0, replicates=300, offset=404, contrasts=CONTRASTS):
    encoder = ColumnTransformer([
        ("categories", OneHotEncoder(drop="first", sparse_output=False), REGRESSORS),
        ("value", StandardScaler(), ["log_value"]),
    ])
    encoder.fit(data)

    def design(frame):
        return np.column_stack([np.ones(len(frame)), encoder.transform(frame)])

    pairs = []
    for variable, level, reference in contrasts:
        if variable == "operation_value":
            low, high = data["log_value"].quantile([0.25, 0.75])
            pairs.append((design(data.assign(log_value=high)), design(data.assign(log_value=low))))
        else:
            pairs.append((design(data.assign(**{variable: level})), design(data.assign(**{variable: reference}))))

    x = design(data)
    banks = data["institution"].unique().tolist()
    codes = pd.Categorical(data["institution"], categories=banks).codes
    rng = np.random.default_rng(SEED + offset)
    draws = [rng.choice(banks, size=len(banks), replace=True) for _ in range(replicates)]
    rows = []
    for outcome, column in (("Any adaptation", "any_adaptation"), ("Adaptation share", "adaptation_share")):
        y = data[column].to_numpy(float)
        beta = fit_ridge_logit(x, y, alpha)
        sampled = []
        for draw in draws:
            weights = np.array([np.sum(draw == bank) for bank in banks], dtype=float)[codes]
            keep = weights > 0
            sampled.append(fit_ridge_logit(x[keep], y[keep], alpha, weights[keep], beta))
        sampled = np.array(sampled).T
        for (variable, level, reference), (x1, x0) in zip(contrasts, pairs):
            distribution = expit(x1 @ sampled).mean(axis=0) - expit(x0 @ sampled).mean(axis=0)
            low, high = np.quantile(distribution, [0.025, 0.975])
            rows.append({"Outcome": outcome, "Variable": variable, "Level": label(level),
                         "Reference": label(reference), "Difference": (expit(x1 @ beta) - expit(x0 @ beta)).mean(),
                         "Low": low, "High": high})
    return pd.DataFrame(rows)


def wild_cluster_test(x, y, clusters, k, seed, replicates=9999):
    groups = clusters.max() + 1
    n, p = x.shape
    bread = np.linalg.pinv(x.T @ x)
    correction = groups / (groups - 1) * (n - 1) / (n - p)
    members = [clusters == g for g in range(groups)]

    def standard_error(scores):
        return math.sqrt(correction * (bread @ scores.T @ scores @ bread)[k, k])

    beta = bread @ x.T @ y
    residual = y - x @ beta
    observed = beta[k] / standard_error(np.stack([x[m].T @ residual[m] for m in members]))

    restricted = np.delete(x, k, axis=1)
    fitted = restricted @ np.linalg.lstsq(restricted, y, rcond=None)[0]
    residual = y - fitted
    projection = bread @ x.T
    base = projection @ fitted
    shift = np.stack([projection[:, m] @ residual[m] for m in members])
    fitted_scores = np.stack([x[m].T @ fitted[m] for m in members])
    residual_scores = np.stack([x[m].T @ residual[m] for m in members])
    moments = np.stack([x[m].T @ x[m] for m in members])

    webb = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(replicates):
        w = rng.choice(webb, size=groups)
        draw = base + w @ shift
        scores = fitted_scores + w[:, None] * residual_scores - np.einsum("gij,j->gi", moments, draw)
        extreme += abs(draw[k] / standard_error(scores)) >= abs(observed)
    return extreme / replicates


def wild_cluster_table(data):
    reference = {"sector": ENERGY, "funding_origin": DOMESTIC}
    columns, names = [np.ones(len(data))], ["intercept"]
    for variable in REGRESSORS:
        base = reference.get(variable, data[variable].value_counts().index[0])
        for level in sorted(data[variable].unique()):
            if level != base:
                columns.append((data[variable] == level).to_numpy(float))
                names.append((variable, level))
    value = data["log_value"]
    columns.append(((value - value.mean()) / value.std()).to_numpy())
    names.append(("operation_value", "75th percentile"))
    x = np.column_stack(columns)
    clusters = pd.factorize(data["institution"])[0]
    rows = []
    for shift, (outcome, column) in zip((0, 7), (("Any adaptation", "any_adaptation"),
                                                 ("Adaptation share", "adaptation_share"))):
        y = data[column].to_numpy(float)
        for i, (variable, level, base) in enumerate(CONTRASTS):
            p = wild_cluster_test(x, y, clusters, names.index((variable, level)), SEED + 31 * i + shift)
            everything = variable == "operation_value"
            rows.append({"Outcome": outcome, "Variable": variable, "Level": label(level), "Wild cluster p": p,
                         "Operations, level": len(data) if everything else (data[variable] == level).sum(),
                         "Operations, reference": len(data) if everything else (data[variable] == base).sum()})
    return pd.DataFrame(rows)


def overlap_sample(data):
    cell = ["credit_type", "borrower_class", "peer_group", "funding_origin", "report_period"]
    pair = data[data["sector"].isin([FOOD, ENERGY])]
    counts = pair.groupby(cell)["sector"].value_counts().unstack(fill_value=0)
    cells = counts.index[(counts[FOOD] >= 5) & (counts[ENERGY] >= 5)]
    return pair.set_index(cell).loc[lambda d: d.index.isin(cells)].reset_index()


def pseudo_r2(data, categories, outcome, with_value):
    parts = [np.ones((len(data), 1)), OneHotEncoder(drop="first", sparse_output=False).fit_transform(data[categories])]
    if with_value:
        value = data["log_value"]
        parts.append(((value - value.mean()) / value.std()).to_numpy()[:, None])
    x, y = np.column_stack(parts), data[outcome].to_numpy(float)
    q = np.clip(expit(x @ fit_ridge_logit(x, y)), 1e-12, 1 - 1e-12)
    m = y.mean()
    null = len(y) * (m * math.log(m) + (1 - m) * math.log(1 - m))
    return 1 - (y * np.log(q) + (1 - y) * np.log(1 - q)).sum() / null


def explanatory_power(data):
    food = data[data["sector"] == FOOD].reset_index(drop=True)
    rows = []
    for sample, frame, taxonomy in (("All operations", data, ["sector"]), ("Food-related sector", food, ["subsector"])):
        for outcome in ("any_adaptation", "adaptation_share"):
            sets = {
                "Taxonomy": (taxonomy, False),
                "Non-taxonomic attributes": (NONTAXONOMIC, True),
                "Institution": (["institution"], False),
                "Taxonomy and non-taxonomic": (taxonomy + NONTAXONOMIC, True),
                "Taxonomy and institution": (taxonomy + ["institution"], False),
                "All": (taxonomy + NONTAXONOMIC + ["institution"], True),
            }
            rows.append({"Sample": sample, "Operations": len(frame), "Outcome": outcome,
                         **{name: pseudo_r2(frame, columns, outcome, value) for name, (columns, value) in sets.items()}})
    return pd.DataFrame(rows)


def bank_permutation_test(data, permutations=999):
    food = data[data["sector"] == FOOD].reset_index(drop=True)
    strata = list(food.groupby(["subsector", "report_period"]).indices.values())
    y = food["adaptation_share"].to_numpy(float)
    banks = pd.factorize(food["institution"])[0]

    def between_share(codes):
        total = between = 0.0
        for rows in strata:
            mean = y[rows].mean()
            total += ((y[rows] - mean) ** 2).sum()
            size = np.bincount(codes[rows])
            means = np.bincount(codes[rows], weights=y[rows])[size > 0] / size[size > 0]
            between += (size[size > 0] * (means - mean) ** 2).sum()
        return between / total

    rng = np.random.default_rng(SEED + 9000)
    observed, null = between_share(banks), []
    for _ in range(permutations):
        shuffled = banks.copy()
        for rows in strata:
            shuffled[rows] = shuffled[rng.permutation(rows)]
        null.append(between_share(shuffled))
    return observed, np.mean(null), (1 + np.sum(np.array(null) >= observed)) / (permutations + 1)


def variance_components(data):
    formula = ("any_adaptation ~ log_value + C(funding_origin) + C(credit_type) + C(borrower_class)"
               " + C(report_period)")
    residual = math.pi ** 2 / 3
    rows = []
    for scale in (0.25, 0.5, 1.0, 2.0):
        model = BinomialBayesMixedGLM.from_formula(
            formula, {"bank": "0 + C(institution)", "sector": "0 + C(sector)"}, data, vcp_p=scale)
        for method, result in (("Variational Bayes", model.fit_vb()), ("Maximum a posteriori", model.fit_map())):
            bank, sector = np.exp(2 * result.vcp_mean)
            total = bank + sector + residual
            rows.append({"Prior scale": scale, "Estimation": method, "Bank variance": bank, "Sector variance": sector,
                         "Bank share": bank / total, "Sector share": sector / total, "Residual share": residual / total})
    return pd.DataFrame(rows)


def catboost_model(seed):
    return CatBoostClassifier(iterations=450, depth=6, learning_rate=0.045, loss_function="Logloss", eval_metric="AUC",
                              auto_class_weights="Balanced", random_seed=seed, l2_leaf_reg=5, verbose=False,
                              allow_writing_files=False)


def predict(kind, categories, x_train, y_train, banks, x_test, seed):
    if kind == "Regularized logistic":
        encoder = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=5), categories),
            ("value", StandardScaler(), ["log_value"]),
        ])
        model = Pipeline([("encoder", encoder),
                          ("logit", LogisticRegression(max_iter=2500, class_weight="balanced", random_state=seed))])
        model.fit(x_train, y_train)
        return model.predict_proba(x_test)[:, 1]
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    fit, stop = next(inner.split(x_train, y_train, banks))
    model = catboost_model(seed)
    model.fit(x_train.iloc[fit], y_train[fit], cat_features=categories,
              eval_set=(x_train.iloc[stop], y_train[stop]), early_stopping_rounds=60)
    return model.predict_proba(x_test)[:, 1]


def tuned_threshold(kind, categories, x, y, banks, seed):
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 11)
    held_out = np.full(len(y), np.nan)
    for train, test in inner.split(x, y, banks):
        if len(np.unique(y[train])) == 2:
            held_out[test] = predict(kind, categories, x.iloc[train], y[train], banks[train], x.iloc[test], seed + 17)
    known = ~np.isnan(held_out)
    grid = np.linspace(0.05, 0.95, 91)
    scores = [balanced_accuracy_score(y[known], held_out[known] >= t) for t in grid]
    return grid[int(np.argmax(scores))]


def validate(data, kind, categories):
    x = data[categories + ["log_value"]]
    y = (data["adaptation_share"] > 0.5).astype(int).to_numpy()
    banks = data["institution"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    probability, tuned, aucs = np.empty(len(y)), np.empty(len(y), dtype=bool), []
    for fold, (train, test) in enumerate(outer.split(x, y, banks), start=1):
        arguments = (kind, categories, x.iloc[train], y[train], banks[train])
        probability[test] = predict(*arguments, x.iloc[test], SEED + fold)
        tuned[test] = probability[test] >= tuned_threshold(*arguments, SEED + fold)
        if len(np.unique(y[test])) == 2:
            aucs.append(roc_auc_score(y[test], probability[test]))
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    calibration = sm.GLM(y, sm.add_constant(np.log(p / (1 - p))), family=sm.families.Binomial()).fit()
    return {"Model": kind, "ROC-AUC": roc_auc_score(y, probability), "Fold minimum": min(aucs),
            "Fold maximum": max(aucs), "PR-AUC": average_precision_score(y, probability),
            "Balanced accuracy, 0.50": balanced_accuracy_score(y, probability >= 0.5),
            "Balanced accuracy, tuned": balanced_accuracy_score(y, tuned),
            "Brier score": brier_score_loss(y, probability), "Calibration slope": calibration.params[1]}


def predictive_table(data):
    return pd.DataFrame([{"Predictor set": name, **validate(data, kind, categories)}
                         for name, categories in PREDICTORS.items()
                         for kind in ("CatBoost", "Regularized logistic")])


def shap_summary(data):
    features = PREDICTORS["Full"] + ["log_value"]
    x, y = data[features], (data["adaptation_share"] > 0.5).astype(int)
    model = catboost_model(SEED)
    model.fit(x, y, cat_features=PREDICTORS["Full"])
    rows = np.random.default_rng(SEED).choice(len(x), size=2500, replace=False)
    sample = x.iloc[rows].reset_index(drop=True)
    pool = Pool(sample, cat_features=PREDICTORS["Full"])
    values = pd.DataFrame(model.get_feature_importance(pool, type="ShapValues")[:, :-1], columns=features)
    importance = values.abs().mean()
    by_sector = values["sector"].groupby(sample["sector"].map(label)).agg(["mean", "size"])
    direction = by_sector.loc[by_sector["size"] >= 15, "mean"]
    groups = {"Sector and subsector": ["sector", "subsector"], "Borrower class and gender": ["borrower_class", "gender"],
              "Funding origin and payment mode": ["funding_origin", "payment_mode"], "Credit type": ["credit_type"],
              "Peer group": ["peer_group"], "Reporting period": ["report_period"], "Operation value": ["log_value"]}
    grouped = pd.Series({name: values[columns].sum(axis=1).abs().mean() for name, columns in groups.items()})
    return importance, direction, grouped / grouped.sum()


def province_table(snapshot, banks):
    last = snapshot[(snapshot["report_date"] == snapshot["report_date"].max()) & snapshot["province"].notna()]
    fishing = last["subsector"] == FISHING

    def shares(frame, column):
        totals = frame.groupby("province")[column].sum()
        return totals / totals.sum()

    table = last.groupby("province")[["mitigation", "adaptation"]].sum() / 1e6
    table.insert(0, "records", last.groupby("province").size())
    table["share_of_mitigation"] = shares(last, "mitigation")
    table["share_of_adaptation"] = shares(last, "adaptation")
    table["share_of_fishing_adaptation"] = shares(last[fishing], "adaptation")
    table["share_of_other_adaptation"] = shares(last[~fishing], "adaptation")
    table = table.fillna(0).sort_values("adaptation", ascending=False)
    gap = bank_bootstrap(last.reset_index(drop=True), "province", banks)
    numbers = {
        "Provincial HHI, adaptation": concentration(last, "province", "adaptation")["hhi"],
        "Provincial HHI, mitigation": concentration(last, "province", "mitigation")["hhi"],
        "Provincial HHI gap": gap["Gap"], "Provincial HHI gap, low": gap["Low"], "Provincial HHI gap, high": gap["High"],
        "Provincial HHI, adaptation without fishing": concentration(last[~fishing], "province", "adaptation")["hhi"],
        "Fishing credit in Guayas, Manabí and El Oro":
            shares(last[fishing], "climate").reindex(["Guayas", "Manabí", "El Oro"]).sum(),
    }
    return table.reset_index(), numbers


def key_numbers(snapshot, operations, stable):
    fishing = operations[operations["subsector"] == FISHING]
    adaptation = fishing["adaptation"].sum()
    other = operations[operations["subsector"] != FISHING]
    mixed, even = mixed_operations(operations)
    recent = reporting_dynamics(snapshot[snapshot["credit_date"] >= "2023-01-01"])
    numbers = {
        "Operation value (USD)": operations["operation_value"].sum(),
        "Climate amount (USD)": operations["climate"].sum(),
        "Mitigation (USD)": operations["mitigation"].sum(),
        "Adaptation (USD)": operations["adaptation"].sum(),
        "Adaptation share": operations["adaptation"].sum() / operations["climate"].sum(),
        "Records originated in the semester": snapshot["in_semester"].mean(),
        "Amount originated in the semester": snapshot.loc[snapshot["in_semester"], "climate"].sum() / snapshot["climate"].sum(),
        "Climate amount of banks in every report": stable["total"].sum() * 1e6 / snapshot["climate"].sum(),
        "Mixed operations": mixed.sum(),
        "Even splits": even.sum(),
        "Even splits, share of climate amount": operations.loc[even, "climate"].sum() / operations["climate"].sum(),
        "Even splits, share of adaptation": operations.loc[even, "adaptation"].sum() / operations["adaptation"].sum(),
        "Fishing share of adaptation": adaptation / operations["adaptation"].sum(),
        "Fishing operations with adaptation": (fishing["adaptation"] > 0).sum(),
        "Fishing, ten largest operations": fishing["adaptation"].nlargest(10).sum() / adaptation,
        "Fishing, median operation (USD)": fishing["operation_value"].median(),
        "All operations, median (USD)": operations.loc[operations["climate"] > 0, "operation_value"].median(),
        "Adaptation outside fishing, agriculture": concentration(other, "subsector", "adaptation")["top_share"],
        "Adaptation outside fishing, even splits":
            other.loc[even[other.index], "adaptation"].sum() / other["adaptation"].sum(),
        "June 2023 adaptation share without 2021-2022 originations": recent["share"].iloc[0] / 100,
    }
    for bank, share in (fishing.groupby("institution")["adaptation"].sum() / adaptation).nlargest(3).items():
        numbers[f"Fishing adaptation, {bank}"] = share
    for bank in operations.loc[even, "institution"].value_counts().index[:2]:
        own = operations["institution"] == bank
        numbers[f"Even splits, {bank}"] = (even & own).sum()
        numbers[f"Even splits, share of climate amount, {bank}"] = (
            operations.loc[even & own, "climate"].sum() / operations.loc[own, "climate"].sum())
    for purpose in ("adaptation", "mitigation"):
        links = operations.groupby(["institution", "sector"])[purpose].sum() / operations[purpose].sum()
        numbers[f"Largest bank-sector link, {purpose}"] = links.max()
        numbers[f"Three largest bank-sector links, {purpose}"] = links.nlargest(3).sum()
    return numbers


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.linewidth": 0.7, "axes.edgecolor": "#475569", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 600,
    })


def save_figure(fig, name):
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)


def halo():
    return [pe.withStroke(linewidth=2, foreground="white")]


def signed(value):
    return f"{value:.3f}".replace("-", "\u2212")


def figure_1():
    steps = [
        ("1. Audit", "Schema, dates,\namounts and exact\nduplicates"),
        ("2. Reconstruct", "Snapshots and\nconservative\noperations"),
        ("3. Describe", "Amounts, shares,\nprofiles and\ntransitions"),
        ("4. Measure", "HHI, normalized\nHHI and entropy;\nbank bootstrap"),
        ("5. Test labels", "Fishing and\neven-split\ncounterfactuals"),
        ("6. Cross-check", "Adjusted contrasts\nand validation on\nheld-out banks"),
    ]
    hypotheses = [
        (17.5, "H3. Dilution over time", "Does the adaptation share fall\nwhen total climate credit grows?"),
        (50, "H1. Concentration gap", "Is reported adaptation more\nconcentrated than mitigation?"),
        (82.5, "H2. Sector, bank and other attributes", "What explains the label once\nthe sector is fixed?"),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.95))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")
    width, gap, bottom, height = 14.6, 2.0, 27, 17
    left = (100 - 6 * width - 5 * gap) / 2
    for i, (title, text) in enumerate(steps):
        x = left + i * (width + gap)
        ax.add_patch(Rectangle((x, bottom), width, height, fc="white", ec=NAVY, lw=0.9))
        ax.add_patch(Rectangle((x, bottom + height - 5.2), width, 5.2, fc="#E6EDF4", ec=NAVY, lw=0.9))
        ax.text(x + width / 2, bottom + height - 2.6, title, ha="center", va="center", fontsize=8, weight="bold", color=NAVY)
        ax.text(x + width / 2, bottom + (height - 5.2) / 2, text, ha="center", va="center", fontsize=7, linespacing=1.3)
        if i < 5:
            ax.add_patch(FancyArrowPatch((x + width, bottom + height / 2), (x + width + gap, bottom + height / 2),
                                         arrowstyle="-|>", mutation_scale=7, lw=1.0, color=NAVY, shrinkA=0, shrinkB=0))
    for x, title, text in hypotheses:
        ax.add_patch(Rectangle((x - 15.5, 3), 31, 13, fc="#FFF7EC", ec=ORANGE, lw=0.9))
        ax.text(x, 12.9, title, ha="center", va="center", fontsize=7.5, weight="bold", color=NAVY)
        ax.text(x, 7.6, text, ha="center", va="center", fontsize=7, linespacing=1.3)
    for step, shift, end in ((2, 0, 17.5), (3, 0, None), (4, -3, 63.2), (4, 3, 74), (5, 0, 88)):
        x = left + step * (width + gap) + width / 2 + shift
        end = x if end is None else end
        ax.plot([x, x, end, end], [bottom, 21.5, 21.5, 17], color=GREY, lw=0.8, ls=(0, (3, 2)))
        ax.add_patch(FancyArrowPatch((end, 18.2), (end, 16), arrowstyle="-|>", mutation_scale=6, lw=0.8, color=GREY,
                                     shrinkA=0, shrinkB=0))
    save_figure(fig, "Figure_1.png")


def figure_2(snapshot, stable):
    every = reporting_dynamics(snapshot)
    ticks = every.index.strftime("%b\n%Y")
    x = np.arange(len(every))
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.75), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.88)
    a.bar(x, every["mitigation"], color=BLUE, width=0.68, label="Mitigation")
    a.bar(x, every["adaptation"], bottom=every["mitigation"], color=ORANGE, width=0.68, label="Adaptation",
          hatch="////", edgecolor="white", linewidth=0)
    a.set_xticks(x, ticks)
    a.set_ylim(0, 1420)
    a.set_ylabel("Reported climate credit (USD million)")
    a.set_title("a  Amount per report", loc="left")
    a.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0)
    b.plot(x, every["share"], color=NAVY, marker="o", ms=4, lw=1.6, label="All reporting banks")
    b.plot(x, stable["share"], color=ORANGE, marker="s", ms=4, lw=1.4, ls=(0, (4, 2)), label="Seven banks in every report")
    b.set_xticks(x, ticks)
    b.set_ylim(30, 82)
    b.set_ylabel("Adaptation share of climate credit (%)")
    b.set_title("b  Adaptation share", loc="left")
    for series, i, offset, color in ((every, 2, 6, NAVY), (every, 6, -11, NAVY), (stable, 6, 6, "#A35604")):
        value = series["share"].iloc[i]
        b.annotate(f"{value:.1f}", (x[i], value), textcoords="offset points", xytext=(0, offset), ha="center",
                   fontsize=7.5, color=color)
    b.legend(loc="upper right", handlelength=2.4)
    save_figure(fig, "Figure_2.png")


def figure_3(operations, bias, sensitivity):
    shares = operations.groupby("sector")[["mitigation", "adaptation"]].sum()
    shares = shares / shares.sum() * 100
    shares = shares.loc[shares.max(axis=1).sort_values().index]
    fig = plt.figure(figsize=(WIDTH, 5.3))
    a = fig.add_axes([0.185, 0.525, 0.795, 0.435])
    b = fig.add_axes([0.185, 0.075, 0.265, 0.315])
    c = fig.add_axes([0.715, 0.075, 0.265, 0.315])

    y = np.arange(len(shares))
    a.barh(y + 0.2, shares["adaptation"], height=0.38, color=ORANGE, hatch="////", edgecolor="white", linewidth=0,
           label="Adaptation")
    a.barh(y - 0.2, shares["mitigation"], height=0.38, color=BLUE, label="Mitigation")
    for i in y:
        for purpose, offset in (("adaptation", 0.2), ("mitigation", -0.2)):
            value = shares[purpose].iloc[i]
            a.text(value + 0.8, i + offset, f"{value:.1f}" if value >= 0.05 else "0", va="center", fontsize=7,
                   color="#333333")
    a.set_yticks(y, [label(s) for s in shares.index])
    a.set_xlim(0, 103)
    a.set_xlabel("Share of the amount reported for each purpose (%)")
    a.set_title("a  Allocation by sector", loc="left")
    a.legend(loc="lower right")

    by_bank = bias[bias["Resampling unit"] == "Institution"].set_index("Dimension")
    layers = [("Funding origin", "funding_origin"), ("Subsector", "subsector"), ("Sector", "sector")]
    for i, (_, dimension) in enumerate(layers):
        row = by_bank.loc[dimension]
        b.plot([row["Low"], row["High"]], [i, i], color=NAVY, lw=1.6, solid_capstyle="butt")
        b.plot(row["Gap"], i, "o", ms=5, color=NAVY)
        b.text(row["Gap"], i + 0.2, signed(row["Gap"]), ha="center", fontsize=7, path_effects=halo())
    b.set_yticks(range(3), [name for name, _ in layers])
    b.set_ylim(-0.5, 2.6)
    b.set_xlabel("HHI gap, adaptation minus mitigation")
    b.set_title("b  Gap by layer", loc="left")

    by_label = sensitivity.set_index("Sample")
    labels = [("Fishing and even\nsplits excluded", "Fishing and even splits excluded"),
              ("Fishing as mitigation", "Fishing classified as mitigation"), ("Fishing excluded", "Fishing excluded"),
              ("Fishing split evenly", "Fishing split evenly"), ("As reported", "Baseline")]
    for i, (_, name) in enumerate(labels):
        row = by_label.loc[name]
        color, marker = (NAVY, "o") if name == "Baseline" else (ORANGE, "s")
        c.plot([row["Sector low"], row["Sector high"]], [i, i], color=color, lw=1.6, solid_capstyle="butt")
        c.plot(row["Sector gap"], i, marker, ms=5, color=color)
        c.text(row["Sector gap"], i + 0.25, signed(row["Sector gap"]), ha="center", fontsize=7, path_effects=halo())
    c.set_yticks(range(5), [name for name, _ in labels])
    c.set_ylim(-0.5, 4.7)
    c.set_xlabel("Sector HHI gap")
    c.set_title("c  Gap under other labels", loc="left")
    for ax in (b, c):
        ax.axvline(0, color=GREY, lw=0.8, ls=(0, (3, 2)))
        ax.set_xlim(-0.28, 0.85)
    for ax in (a, b, c):
        ax.tick_params(axis="y", length=0)
    save_figure(fig, "Figure_3.png")


def money(value):
    millions = value / 1e6
    if millions >= 9.95:
        return f"${millions:,.0f}M"
    return f"${millions:.1f}M" if millions >= 0.1 else "<$0.1M"


def figure_4(operations):
    amounts, adaptation = (operations.pivot_table(index="institution", columns="sector", values=column, aggfunc="sum",
                                                  fill_value=0.0) for column in ("climate", "adaptation"))
    rows = amounts.sum(axis=1).sort_values(ascending=False).index
    columns = amounts.sum().sort_values(ascending=False).index
    amounts = amounts.loc[rows, columns]
    share = (adaptation.loc[rows, columns] / amounts.replace(0, np.nan) * 100).to_numpy()
    wrapped = {"Food-related sector": "Food-\nrelated", "Industrial processes": "Industrial\nprocesses",
               "Waste management": "Waste\nmanage-\nment", "Land use and forestry": "Land use\nand\nforestry",
               "Water resources": "Water\nresources", "Human settlements": "Human\nsettle-\nments",
               "Cross-cutting": "Cross-\ncutting"}
    fig = plt.figure(figsize=(WIDTH, 5.35))
    ax = fig.add_axes([0.185, 0.145, 0.805, 0.755])
    colors = LinearSegmentedColormap.from_list("purpose", [BLUE, "#F7FAFC", ORANGE])
    image = ax.imshow(np.ma.masked_invalid(share), cmap=colors, vmin=0, vmax=100, aspect="auto")
    for i, k in np.ndindex(share.shape):
        if np.isnan(share[i, k]):
            ax.text(k, i, "\u2013", ha="center", va="center", fontsize=7.5, color="#9AA5B1")
            continue
        color = "white" if share[i, k] < 5 else "black"
        ax.text(k, i - 0.17, f"{share[i, k]:.0f}%", ha="center", va="center", fontsize=8, weight="bold", color=color)
        ax.text(k, i + 0.21, money(amounts.iat[i, k]), ha="center", va="center", fontsize=7.5, color=color)
    ax.set_xticks(range(len(columns)), [wrapped.get(label(c), label(c)) for c in columns], fontsize=7.5)
    ax.set_yticks(range(len(rows)), [r.replace("Desarrollo del", "Desarrollo\ndel") for r in rows], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, cax=fig.add_axes([0.335, 0.085, 0.5, 0.022]), orientation="horizontal",
                       ticks=[0, 25, 50, 75, 100])
    bar.outline.set_visible(False)
    bar.set_label("Adaptation share of the climate credit in the cell (%)", fontsize=8)
    bar.ax.tick_params(labelsize=7.5)
    save_figure(fig, "Figure_4.png")


def figure_5(operations):
    data = operations[operations["climate"] > 0].copy()
    total = data["climate"].sum()
    layers = ["origin", "bank", "sector_group"]
    for layer, column, n, other in (("origin", "funding_origin", 3, "Other funding"),
                                    ("bank", "institution", 5, "Other institutions"),
                                    ("sector_group", "sector", 5, "Other sectors")):
        largest = data.groupby(column)["climate"].sum().nlargest(n).index
        data[layer] = data[column].where(data[column].isin(largest), other)

    left, width, gap = [0.0, 0.335, 0.69, 0.982], 0.018, 0.022
    scale = 1 - 5 * gap
    colors = {"mitigation": BLUE, "adaptation": ORANGE}
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0))
    ax.set_position([0.01, 0.01, 0.98, 0.98])
    ax.axis("off")

    nodes = []
    for layer in layers:
        totals = data.groupby(layer)["climate"].sum().sort_values(ascending=False)
        order = sorted(totals.index, key=lambda name: name.startswith("Other"))
        top = 1 - (1 - scale - gap * (len(order) - 1)) / 2
        nodes.append({})
        for name in order:
            height = totals[name] / total * scale
            nodes[-1][name] = (top - height, top)
            top -= height + gap
    top = 1 - (1 - scale - gap) / 2
    nodes.append({})
    for purpose in colors:
        height = data[purpose].sum() / total * scale
        nodes[-1][purpose] = (top - height, top)
        top -= height + gap

    def ribbon(x0, x1, start, end, color):
        (a0, a1), (b0, b1), middle = start, end, (x0 + x1) / 2
        points = [(x0, a1), (middle, a1), (middle, b1), (x1, b1), (x1, b0), (middle, b0), (middle, a0), (x0, a0), (x0, a1)]
        codes = [Curve.MOVETO, *[Curve.CURVE4] * 3, Curve.LINETO, *[Curve.CURVE4] * 3, Curve.CLOSEPOLY]
        ax.add_patch(PathPatch(Curve(points, codes), fc=color, ec="none", alpha=0.42))

    def stack(tops, node, height):
        tops[node] -= height
        return tops[node], tops[node] + height

    for i in range(2):
        flows = data.groupby([layers[i], layers[i + 1]])[list(colors)].sum() / total * scale
        leaving = {name: top for name, (_, top) in nodes[i].items()}
        arriving = {name: top for name, (_, top) in nodes[i + 1].items()}
        starts, ends = {}, {}
        for purpose in colors:
            for a in nodes[i]:
                for b in nodes[i + 1]:
                    starts[purpose, a, b] = stack(leaving, a, flows[purpose].get((a, b), 0.0))
            for b in nodes[i + 1]:
                for a in nodes[i]:
                    ends[purpose, a, b] = stack(arriving, b, flows[purpose].get((a, b), 0.0))
        for key, start in starts.items():
            if start[1] - start[0] > 1e-5:
                ribbon(left[i] + width, left[i + 1], start, ends[key], colors[key[0]])

    flows = data.groupby("sector_group")[list(colors)].sum() / total * scale
    leaving = {name: top for name, (_, top) in nodes[2].items()}
    arriving = {name: top for name, (_, top) in nodes[3].items()}
    for purpose, color in colors.items():
        for name in nodes[2]:
            height = flows.loc[name, purpose]
            ribbon(left[2] + width, left[3], stack(leaving, name, height), stack(arriving, purpose, height), color)
        low, high = nodes[3][purpose]
        ax.add_patch(Rectangle((left[3], low), width, high - low, fc=color, ec="none"))
        ax.text(left[3] - 0.008, (low + high) / 2, f"{purpose.capitalize()}\n{data[purpose].sum() / total:.1%}", ha="right",
                va="center", fontsize=8, weight="bold", color="black", path_effects=halo())

    wrapped = {"Domestic private bank resources": "Domestic private\nbank resources",
               "International multilateral": "International\nmultilateral",
               "International bilateral": "International\nbilateral"}
    for x, layer in zip(left, nodes[:3]):
        for name, (low, high) in layer.items():
            ax.add_patch(Rectangle((x, low), width, high - low, fc=NAVY, ec="none"))
            text = wrapped.get(label(name), label(name))
            separator = "\n" if high - low > 0.075 and "\n" not in text else " "
            ax.text(x + width + 0.006, (low + high) / 2, f"{text}{separator}({(high - low) / scale:.1%})", ha="left",
                    va="center", fontsize=7, linespacing=1.15, path_effects=halo())
    for x, title, side in ((left[0], "Funding origin", "left"), (left[1], "Institution", "left"),
                           (left[2], "Sector", "left"), (1.0, "Purpose", "right")):
        ax.text(x, 1.03, title, ha=side, va="bottom", fontsize=8.5, weight="bold", color=NAVY)
    ax.set_xlim(-0.002, 1.002)
    ax.set_ylim(-0.005, 1.075)
    save_figure(fig, "Figure_5.png")


def figure_b1(importance, direction):
    names = {"sector": "Sector", "subsector": "Subsector", "funding_origin": "Funding origin",
             "borrower_class": "Borrower class", "peer_group": "Bank peer group", "gender": "Borrower gender",
             "credit_type": "Credit type", "report_period": "Reporting period", "log_value": "Operation value (log)",
             "payment_mode": "Payment mode"}
    importance, direction = importance.sort_values(), direction.sort_values()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
    a.set_position([0.175, 0.155, 0.31, 0.745])
    b.set_position([0.685, 0.155, 0.30, 0.745])
    a.barh([names[i] for i in importance.index], importance, color=NAVY, height=0.66)
    a.set_xlabel("Mean absolute SHAP value")
    a.set_title("a  Predictor importance", loc="left")
    b.barh(direction.index, direction, color=[BLUE if v < 0 else ORANGE for v in direction], height=0.6)
    b.axvline(0, color=GREY, lw=0.8)
    b.set_xlabel("Mean signed SHAP value (log-odds)")
    b.set_title("b  Direction by sector", loc="left")
    for ax in (a, b):
        ax.tick_params(axis="y", length=0)
    save_figure(fig, "Figure_B1.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw, snapshot, operations = load_data()
    banks = operations["institution"].unique().tolist()
    tables = {}

    print("Sample and reporting dynamics")
    tables["A1"], tables["1"], tables["B2"], tables["B1"] = sample_tables(raw, snapshot, operations)
    tables["2"], stable = dynamics_table(snapshot)
    tables["B3"] = shift_share(snapshot)
    tables["B10"], numbers = province_table(snapshot, banks)
    numbers = {**key_numbers(snapshot, operations, stable), **numbers}

    print("Concentration")
    tables["3"], tables["B4"] = concentration_tables(operations, banks)
    tables["4"] = sensitivity_table(snapshot, operations, banks)
    tables["B5"] = leave_one_out(operations)

    print("Adjusted models")
    data = model_sample(operations)
    baseline = adjusted_contrasts(data)
    tables["5"] = baseline.merge(wild_cluster_table(data), on=["Outcome", "Variable", "Level"])
    tables["B6"] = pd.concat([
        adjusted_contrasts(data, alpha=0.1).assign(Specification="alpha = 0.1"),
        baseline.assign(Specification="alpha = 1"),
        adjusted_contrasts(data, alpha=10.0).assign(Specification="alpha = 10"),
        adjusted_contrasts(data, replicates=999, offset=999).assign(Specification="alpha = 1, 999 replications"),
        adjusted_contrasts(overlap_sample(data), offset=505, contrasts=CONTRASTS[:1]).assign(Specification="Overlap sample"),
        adjusted_contrasts(model_sample(operations[~mixed_operations(operations)[0]]), offset=606)
        .assign(Specification="Mixed operations excluded"),
    ])
    tables["B7"] = explanatory_power(data)
    tables["B8"] = variance_components(data)
    between, null, p = bank_permutation_test(data)
    numbers.update({"Between-bank variance share": between, "Between-bank variance share, shuffled": null,
                    "Permutation p": p, "Overlap sample, operations": len(overlap_sample(data))})

    print("Predictive validation")
    tables["B9"] = predictive_table(data)
    tables["6"] = tables["B9"][tables["B9"]["Predictor set"] != "Aligned with regression"]
    importance, direction, groups = shap_summary(data)
    numbers.update({f"SHAP share, {name}": share for name, share in groups.items()})

    print("Figures")
    set_style()
    figure_1()
    figure_2(snapshot, stable)
    figure_3(operations, tables["B4"], tables["4"])
    figure_4(operations)
    figure_5(operations)
    figure_b1(importance, direction)

    tables["Key numbers"] = pd.DataFrame(numbers.items(), columns=["Quantity", "Value"])
    with pd.ExcelWriter(OUTPUT / "tables.xlsx") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name if name == "Key numbers" else f"Table {name}", index=False)
    print(f"Results saved in {OUTPUT}")


if __name__ == "__main__":
    main()
