"""Simula conteos y compara Poisson sin penalización con Poisson Ridge."""

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import t
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 2026
SIZES = (100, 400, 1600)
DISPERSIONS = (0, 1)
TEST_SIZE = 4000
ALPHAS = np.logspace(-4, 2, 13)
BETA = np.zeros(20)
BETA[[0, 3, 7, 11, 15]] = [0.35, -0.25, 0.20, 0.15, -0.10]
INDICES = np.arange(BETA.size)
COVARIANCE = 0.7 ** np.abs(INDICES[:, None] - INDICES)
CHOLESKY = np.linalg.cholesky(COVARIANCE)
INTERCEPT = np.log(2) - (BETA @ COVARIANCE @ BETA) / 2


def sample_counts(design, dispersion, generator):
    mean = np.exp(INTERCEPT + design @ BETA)
    if dispersion == 0:
        return generator.poisson(mean)
    return generator.negative_binomial(1 / dispersion, 1 / (1 + dispersion * mean))


def fit_models(x_train, y_train, fold_seed, *, solver, max_iter, tolerance):
    pipeline = make_pipeline(
        StandardScaler(),
        PoissonRegressor(alpha=0, solver=solver, max_iter=max_iter, tol=tolerance),
    )
    baseline = pipeline.fit(x_train, y_train)
    search = GridSearchCV(
        pipeline,
        {"poissonregressor__alpha": ALPHAS},
        scoring="neg_mean_poisson_deviance",
        cv=KFold(n_splits=5, shuffle=True, random_state=fold_seed),
        error_score="raise",
    ).fit(x_train, y_train)
    return baseline, search.best_estimator_, search.best_params_["poissonregressor__alpha"]


def coefficient_rmse(model):
    coefficients = model.named_steps["poissonregressor"].coef_
    scales = model.named_steps["standardscaler"].scale_
    return float(np.sqrt(np.mean((coefficients / scales - BETA) ** 2)))


def run_replicate(n, replicate):
    streams = np.random.SeedSequence([SEED, n, replicate]).spawn(7)
    train_x_rng, test_x_rng = map(np.random.default_rng, streams[:2])
    fold_seed = int(streams[2].generate_state(1)[0])
    rows = []
    with threadpool_limits(limits=1):
        x_train = train_x_rng.standard_normal((n, BETA.size)) @ CHOLESKY.T
        x_test = test_x_rng.standard_normal((TEST_SIZE, BETA.size)) @ CHOLESKY.T
        for dispersion in DISPERSIONS:
            train_y_rng, test_y_rng = map(
                np.random.default_rng, streams[3 + 2 * dispersion:5 + 2 * dispersion]
            )
            y_train = sample_counts(x_train, dispersion, train_y_rng)
            y_test = sample_counts(x_test, dispersion, test_y_rng)
            retried = False
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    baseline, ridge, alpha = fit_models(
                        x_train, y_train, fold_seed, solver="newton-cholesky",
                        max_iter=1000, tolerance=1e-8,
                    )
                except ConvergenceWarning:
                    retried = True
                    try:
                        baseline, ridge, alpha = fit_models(
                            x_train, y_train, fold_seed, solver="lbfgs",
                            max_iter=5000, tolerance=1e-6,
                        )
                    except ConvergenceWarning as exc:
                        raise RuntimeError(
                            f"Fallo de convergencia: n={n}, dispersión={dispersion}, réplica={replicate}"
                        ) from exc

            dev_baseline = mean_poisson_deviance(y_test, baseline.predict(x_test))
            dev_ridge = mean_poisson_deviance(y_test, ridge.predict(x_test))
            rows.append({
                "n": n,
                "dispersion": dispersion,
                "replica": replicate,
                "alpha_ridge": alpha,
                "devianza_poisson": dev_baseline,
                "devianza_ridge": dev_ridge,
                "diferencia_devianza": dev_baseline - dev_ridge,
                "rmse_coef_poisson": coefficient_rmse(baseline),
                "rmse_coef_ridge": coefficient_rmse(ridge),
                "reintento": int(retried),
            })
    return rows


def monte_carlo_interval(values):
    values = np.asarray(values)
    center = values.mean()
    margin = t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size)
    return center, center - margin, center + margin


def summarize(rows):
    summary = []
    contrasts = []
    for n in SIZES:
        differences = {}
        for dispersion in DISPERSIONS:
            group = [row for row in rows if row["n"] == n and row["dispersion"] == dispersion]
            delta = np.array([row["diferencia_devianza"] for row in group])
            differences[dispersion] = delta
            center, lower, upper = monte_carlo_interval(delta)
            alphas = np.array([row["alpha_ridge"] for row in group])
            summary.append({
                "n": n,
                "dispersion": dispersion,
                "replicas": len(group),
                "devianza_poisson": np.mean([row["devianza_poisson"] for row in group]),
                "devianza_ridge": np.mean([row["devianza_ridge"] for row in group]),
                "diferencia_devianza": center,
                "ic95_inferior": lower,
                "ic95_superior": upper,
                "proporcion_mejora": np.mean(delta > 0),
                "rmse_coef_poisson": np.mean([row["rmse_coef_poisson"] for row in group]),
                "rmse_coef_ridge": np.mean([row["rmse_coef_ridge"] for row in group]),
                "alpha_mediana": np.median(alphas),
                "alpha_minimo_elegido": np.count_nonzero(alphas == ALPHAS[0]),
                "alpha_maximo_elegido": np.count_nonzero(alphas == ALPHAS[-1]),
                "reintentos": sum(row["reintento"] for row in group),
            })
        center, lower, upper = monte_carlo_interval(differences[1] - differences[0])
        contrasts.append({
            "n": n,
            "diferencia_de_ganancias": center,
            "ic95_inferior": lower,
            "ic95_superior": upper,
        })
    return summary, contrasts


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path, summary):
    fig, (deviance_ax, coefficient_ax) = plt.subplots(
        1, 2, figsize=(10.4, 4.0), layout="constrained"
    )
    x = np.arange(len(SIZES))
    deviance_ax.axhline(0, color="0.4", linestyle="--", linewidth=1)
    for dispersion, color, label in [(0, "#175881", "Poisson"), (1, "#984625", "NB2")]:
        group = [row for row in summary if row["dispersion"] == dispersion]
        delta = np.array([row["diferencia_devianza"] for row in group])
        lower = np.array([row["ic95_inferior"] for row in group])
        upper = np.array([row["ic95_superior"] for row in group])
        deviance_ax.errorbar(
            x + (dispersion - 0.5) * 0.14, delta, yerr=[delta - lower, upper - delta],
            fmt="o-", color=color, capsize=4, label=label,
        )
        for model, style, name in [
            ("poisson", "--", "Sin penalización"), ("ridge", "-", "Ridge")
        ]:
            coefficient_ax.plot(
                x, [row[f"rmse_coef_{model}"] for row in group],
                marker="o", linestyle=style, color=color, label=f"{label} · {name}",
            )
    deviance_ax.set_title("A. Ganancia predictiva de Ridge")
    deviance_ax.set_ylabel("Devianza sin penalización − devianza Ridge")
    coefficient_ax.set_title("B. Recuperación de coeficientes")
    coefficient_ax.set_ylabel("RMSE promedio de los coeficientes")
    for ax in (deviance_ax, coefficient_ax):
        ax.set_xticks(x, labels=SIZES)
        ax.set_xlabel("Observaciones de entrenamiento")
        ax.grid(axis="y", color="0.9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", type=int, default=200, help="Réplicas por escenario")
    parser.add_argument("--jobs", type=int, default=2, help="Procesos de simulación")
    parser.add_argument("--salida", type=Path, default=Path("resultados"))
    args = parser.parse_args()
    if args.replicas < 2 or args.jobs < 1:
        parser.error("Se requieren al menos dos réplicas y un proceso.")

    pairs = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_replicate)(n, replicate)
        for n in SIZES
        for replicate in range(1, args.replicas + 1)
    )
    rows = [row for pair in pairs for row in pair]
    summary, contrasts = summarize(rows)
    args.salida.mkdir(parents=True, exist_ok=True)
    write_csv(args.salida / "replicas.csv", rows)
    write_csv(args.salida / "resumen.csv", summary)
    write_csv(args.salida / "contraste_dispersion.csv", contrasts)
    plot_summary(args.salida / "efecto_ridge.png", summary)
    print(f"{len(rows)} comparaciones pareadas guardadas en {args.salida}")


if __name__ == "__main__":
    main()
