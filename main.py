from typing import Iterable, List


def first_difference(values: Iterable[float]) -> List[float]:
    """Retorna a primeira diferenciação (Δ) da sequência."""
    values = list(values)
    if len(values) < 2:
        return []
    return [curr - prev for prev, curr in zip(values, values[1:])]


def estimate_phi(differences: List[float]) -> float:
    """Estima o parâmetro phi de um AR(1) aplicando mínimos quadrados."""
    if len(differences) < 2:
        return 0.0
    x = differences[:-1]
    y = differences[1:]
    numerator = sum(curr * prev for prev, curr in zip(x, y))
    denominator = sum(prev * prev for prev in x)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def forecast_arima_110(series: List[float]) -> float:
    """Gera a próxima previsão com ARIMA(1,1,0) usando estimação manual."""
    if not series:
        raise ValueError("A série não pode estar vazia.")
    differences = first_difference(series)
    if not differences:
        # Sem dinâmica suficiente: retorna o último valor observado
        return float(series[-1])

    phi = estimate_phi(differences)
    next_difference = phi * differences[-1]
    return series[-1] + next_difference


def main() -> None:
    weeks = [1, 2, 3, 4, 5]
    sales = [50, 53, 52, 54, 55]

    differences = first_difference(sales)

    print("Primeira diferenciação (Δvendas):")
    for week, diff_value in zip(weeks[1:], differences):
        print(f"Semana {week}: {diff_value:.2f}")

    forecast = forecast_arima_110(sales)
    next_week = weeks[-1] + 1

    print("\nPrevisão ARIMA(1,1,0):")
    print(f"Vendas previstas para a semana {next_week}: {forecast:.2f}")


if __name__ == "__main__":
    main()
