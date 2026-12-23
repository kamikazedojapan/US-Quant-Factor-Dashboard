import math
from collections.abc import Mapping


def calculate_portfolio_equity(
  quantities: Mapping[str, float],
  prices: Mapping[str, float],
  cash: float = 0.0,
) -> float:
  """Calcula o patrimonio marcado no mercado"""

  equity = float(cash)

  if not math.isfinite(equity):
    raise ValueError("O caixa deve ser finito. ")

  for ticker, quantity in quantities.items():
    if ticker not in prices:
      raise ValueError(f"Preço ausente: {ticker}")

    quantity = float(quantity)
    price = float(prices[ticker])

    if not math.isfinite(quantity) or quantity < 0:
      raise ValueError(f"Quantidade inválida: {ticker}")

    if not math.isfinite(price) or price <= 0:
      raise ValueError(f"Preço inválido: {ticker}")

    equity += quantity * price

  return equity

def calculate_portfolio_weights(
    quantities: Mapping[str, float],
    prices: Mapping[str, float],
    cash: float = 0.0,
) -> dict[str, float]:
    """Calcula os pesos dos ativos no patrimônio total."""

    equity = calculate_portfolio_equity(
        quantities=quantities,
        prices=prices,
        cash=cash,
    )

    if equity <= 0:
        raise ValueError(
            "O patrimônio deve ser maior que zero."
        )

    weights = {}

    for ticker, quantity in quantities.items():
        market_value = quantity * prices[ticker]
        weights[ticker] = market_value / equity

    return weights

def calculate_rebalance_orders(
    quantities: Mapping[str, float],
    prices: Mapping[str, float],
    target_weights: Mapping[str, float],
    cash: float = 0.0,
) -> dict[str, float]:
    """Calcula ordens para atingir os pesos-alvo.

    Quantidades positivas representam compras.
    Quantidades negativas representam vendas.

    Premissas: ações fracionárias, sem custos,
    carteira comprada e totalmente investida.
    """

    equity = calculate_portfolio_equity(
        quantities=quantities,
        prices=prices,
        cash=cash,
    )

    if equity <= 0:
        raise ValueError("Patrimônio deve ser positivo.")

    for ticker, weight in target_weights.items():
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Peso inválido: {ticker}")

    if not math.isclose(
        sum(target_weights.values()),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError("Os pesos-alvo devem somar 100%.")

    orders = {}

    all_tickers = set(quantities) | set(target_weights)

    for ticker in sorted(all_tickers):
        if ticker not in prices:
            raise ValueError(f"Preço ausente: {ticker}")

        price = float(prices[ticker])

        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Preço inválido: {ticker}")

        current_quantity = float(
            quantities.get(ticker, 0.0)
        )

        target_weight = float(
            target_weights.get(ticker, 0.0)
        )

        target_quantity = (
            equity * target_weight / price
        )

        delta_quantity = (
            target_quantity - current_quantity
        )

        if abs(delta_quantity) > 1e-12:
            orders[ticker] = delta_quantity

    return orders

def execute_rebalance_orders(
    quantities: Mapping[str, float],
    prices: Mapping[str, float],
    orders: Mapping[str, float],
    cash: float = 0.0,
    cost_rate: float = 0.0,
) -> tuple[dict[str, float], float, float]:
    """Executa ordens com custos proporcionais.

    Valores positivos representam compras.
    Valores negativos representam vendas.

    Não permite posições vendidas nem financeamento por caixa negativo
    """

    if not math.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("Taxa de custo inválida.")

    # Valida as posições e os preços existentes.
    calculate_portfolio_equity(
        quantities=quantities,
        prices=prices,
        cash=cash,
    )

    if cash < 0:
        raise ValueError("Caixa inicial negativo")

    new_quantities = dict(quantities)
    gross_notional = 0.0
    signed_notional = 0.0

    for ticker, delta in orders.items():
        if ticker not in prices:
            raise ValueError(f"Preço ausente: {ticker}")

        price = float(prices[ticker])
        delta = float(delta)

        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Preço inválido: {ticker}")

        if not math.isfinite(delta):
            raise ValueError(f"Ordem inválida: {ticker}")

        current_quantity = new_quantities.get(ticker, 0.0)
        updated_quantity = current_quantity + delta

        if updated_quantity < -1e-9:
            raise ValueError(f"Venda excede a posição: {ticker}")

        new_quantities[ticker] = max(
            0.0, updated_quantity
        )

        signed_notional += delta * price
        gross_notional += abs(delta) * price

    transaction_cost = gross_notional * cost_rate

    new_cash = (
        cash - signed_notional - transaction_cost
    )

    if new_cash < -1e-9:
        raise ValueError("Caixa insuficiente para execução")

    # Elimina resíduos negativos de arredondamento
    if new_cash < 0:
        new_cash = 0.0

    return new_quantities, new_cash, transaction_cost
