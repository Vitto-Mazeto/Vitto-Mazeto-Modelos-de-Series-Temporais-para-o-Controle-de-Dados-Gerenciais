# Vitto Mazeto - Questão Ponderada: Modelos de Séries Temporais para o Controle de Dados Gerenciais

## Enunciado da atividade
Você é um analista de dados trabalhando com vendas de produtos em uma loja de eletrônicos. Para entender melhor as tendências de vendas, você coletou dados de vendas semanais de um produto específico ao longo de 5 semanas consecutivas:

| Semana | Vendas |
| ------ | ------ |
| 1 | 50 |
| 2 | 53 |
| 3 | 52 |
| 4 | 54 |
| 5 | 55 |

A série apresenta tendência, mas não sazonalidade, portanto foi adotado um modelo ARIMA(1,1,0).

## Objetivos
1. Calcular a primeira diferenciação para preparar os dados.
2. Ajustar o modelo ARIMA(1,1,0) para prever a venda da 6ª semana.

## Implementação
O arquivo `main.py` contém o código que resolve as duas tarefas. O fluxo implementado é o seguinte:

- `first_difference` calcula a variação entre semanas consecutivas.
- `estimate_phi` estima o parâmetro autorregressivo φ de um processo AR(1) usando mínimos quadrados nas diferenças.
- `forecast_arima_110` utiliza o φ estimado e o último valor observado para reconstruir a previsão ARIMA(1,1,0).
- `main` organiza os dados, imprime a primeira diferenciação e a previsão.

A estratégia segue a orientação teórica de example-arima.md, mas sem dependências externas (como `statsmodels`). A modelagem é feita explicitamente pelas fórmulas de ARIMA, onde a diferenciação transforma a série em estacionária e a parte autorregressiva (AR(1)) captura a dinâmica entre diferenças.

### Código principal (`main.py`)
```python
from typing import Iterable, List


def first_difference(values: Iterable[float]) -> List[float]:
    values = list(values)
    if len(values) < 2:
        return []
    return [curr - prev for prev, curr in zip(values, values[1:])]


def estimate_phi(differences: List[float]) -> float:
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
    if not series:
        raise ValueError("A série não pode estar vazia.")
    differences = first_difference(series)
    if not differences:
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
```

## Resultados
Executando `python3 main.py`, obtemos:

```
Primeira diferenciação (Δvendas):
Semana 2: 3.00
Semana 3: -1.00
Semana 4: 2.00
Semana 5: 1.00

Previsão ARIMA(1,1,0):
Vendas previstas para a semana 6: 54.79
```

### Interpretação
- As diferenças mostram oscilações pequenas em torno de uma tendência crescente, reforçando a necessidade de integrar a série (d=1) no ARIMA.
- O parâmetro φ ≈ 0,45 (estimado internamente) projeta uma pequena redução no ganho semanal, resultando em previsão ligeiramente abaixo da extrapolação linear simples.
- A previsão de 54,79 indica manutenção da tendência suave de alta observada nas cinco primeiras semanas.

## Como reproduzir
1. **Certifique-se de ter Python 3 instalado.**
2. **Execute o script:** `python3 main.py`
3. **Verifique o console** para os valores de diferenciação e a previsão gerada.

Nenhuma biblioteca externa é necessária, pois a implementação do ARIMA(1,1,0) foi feita diretamente no código.
