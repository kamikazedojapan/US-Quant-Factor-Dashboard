import pytest

from src.portfolio_accounting import calculate_portfolio_equity
from src.portfolio_accounting import calculate_portfolio_weights
from src.portfolio_accounting import calculate_rebalance_orders
from src.portfolio_accounting import execute_rebalance_orders

def test_portfolio_equity_follows_market_prices():
    quantities = {
        "AAA": 5.0,
        "BBB": 5.0,
    }

    initial_prices = {
        "AAA": 100.0,
        "BBB": 100.0,
    }

    day_one_prices = {
        "AAA": 110.0,
        "BBB": 100.0,
    }

    day_two_prices = {
        "AAA": 121.0,
        "BBB": 100.0,
    }

    assert calculate_portfolio_equity(
        quantities, initial_prices, cash=0.0
    ) == pytest.approx(1000.0)

    assert calculate_portfolio_equity(
        quantities, day_one_prices, cash=0.0
    ) == pytest.approx(1050.0)

    assert calculate_portfolio_equity(
        quantities, day_two_prices, cash=0.0
    ) == pytest.approx(1105.0)

    assert quantities == {"AAA": 5.0, "BBB": 5.0}

def test_portfolio_weights_follow_market_values():
    quantities = {"AAA": 5.0, "BBB": 5.0}

    prices = {
        "AAA": 110.0,
        "BBB": 100.0,
    }

    weights = calculate_portfolio_weights(
        quantities=quantities,
        prices=prices,
        cash=0.0,
    )

    assert weights["AAA"] == pytest.approx(550 / 1050)
    assert weights["BBB"] == pytest.approx(500 / 1050)

    assert sum(weights.values()) == pytest.approx(1.0)

def test_rebalance_orders_restore_equal_weights():
    quantities = {"AAA": 5.0, "BBB": 5.0}
    prices = {"AAA": 121.0, "BBB": 100.0}
    target_weights = {"AAA": 0.5, "BBB": 0.5}

    orders = calculate_rebalance_orders(
        quantities=quantities,
        prices=prices,
        target_weights=target_weights,
        cash=0.0
    )

    assert orders["AAA"] == pytest.approx(-52.5 / 121)
    assert orders["BBB"] == pytest.approx(52.5 / 100)

    new_quantities = {
        ticker: quantities.get(ticker, 0.0) + delta
        for ticker, delta in orders.items()
    }

    new_cash = -sum(
        delta * prices[ticker]
        for ticker, delta in orders.items()
    )

    equity = calculate_portfolio_equity(
        new_quantities, prices, cash=new_cash
    )

    weights = calculate_portfolio_weights(
        new_quantities, prices, cash=new_cash
    )

    assert new_cash == pytest.approx(0.0)
    assert equity == pytest.approx(1105.0)
    assert weights["AAA"] == pytest.approx(0.5)
    assert weights["BBB"] == pytest.approx(0.5)

def test_execute_rebalance_without_costs():
    quantities = {"AAA": 5.0, "BBB": 5.0}
    prices = {"AAA": 121.0, "BBB": 100.0}

    orders = {
        "AAA": -52.5 / 121.0,
        "BBB": 52.5 / 100.0,
    }

    positions, cash, costs = execute_rebalance_orders(
        quantities=quantities,
        prices=prices,
        orders=orders,
        cash=0.0,
        cost_rate=0.0,
    )

    assert cash == pytest.approx(0.0)
    assert costs == pytest.approx(0.0)

    equity = calculate_portfolio_equity(
        positions, prices, cash
    )

    assert equity == pytest.approx(1105.0)

def test_exectution_deducts_transactions_costs():
    quantities = {"AAA": 5.0, "BBB":5.0}
    prices = {"AAA": 121.0, "BBB": 100.0}

    orders = {
        "AAA": -52.5 / 121.0,
        "BBB": 52.0 / 100.0,
    }

    positions, cash, costs = execute_rebalance_orders(
        quantities=quantities,
        prices=prices,
        orders=orders,
        cash=0.0,
        cost_rate=0.001,
    )

    assert costs == pytest.approx(0.1045)
    assert cash == pytest.approx(0.3955)

    equity = calculate_portfolio_equity(
        positions, prices, cash
    )

    assert equity == pytest.approx(1104.8955)

def test_execution_rejects_insufficient_cash():
    quantities = {"AAA": 5.0, "BBB": 5.0}
    prices = {"AAA": 121.0, "BBB": 100.0}

    orders = {
        "AAA": -52.5 / 121.0,
        "BBB": 52.5 / 100.0,
    }

    with pytest.raises(ValueError, match="Caixa insuficiente"):
        execute_rebalance_orders(
            quantities=quantities,
            prices=prices,
            orders=orders,
            cash=0.0,
            cost_rate=0.001,
        )