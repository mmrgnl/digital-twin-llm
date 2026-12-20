"""Учебные цепи коллег (ветка feat/willems-mvp) в формате канона dtllm.

В прототипе коллег коэффициент стоимости `c_i` задавался напрямую, у нас он выводится из сырых
параметров: `coef_j = 0.2 * z * cum_cost_j * cum_std_j`. Сырые параметры подобраны так, чтобы
выведенные коэффициенты совпали с прежними. Уровень обслуживания Phi(1) даёт z = 1.
Клиентский предел `max_service_time` у стока соответствует `max_outbound_service_time` коллег.
"""

from dtllm.tasks.gsm.canon.load import Chain, Stage

SL_Z1 = 0.8413447460685429  # Phi(1): z = 1 с точностью до 1e-15


def stage(i, t, depth, *, cost=0.0, std=0.0, sl=0.0, mst=0.0):
    return Stage(id=i, stage_time=float(t), stage_cost=float(cost), avg_demand=0.0, std_dev_demand=float(std),
                 service_level=sl, max_service_time=float(mst), rel_depth=depth, stage_time_std=None)


def toy_chain(chain_id, stages, arcs) -> Chain:
    return Chain(chain_id, {}, {}, tuple(stages), tuple(arcs))


def warehouse_shop() -> Chain:
    """warehouse (T=4, c=1) -> shop (T=1, c=3, клиентский предел S=0). Коэффициенты 1 и 3."""
    return toy_chain("toy_warehouse_shop", [
        stage("warehouse", 4, 1, cost=1.0),
        stage("shop", 1, 0, cost=2.0, std=5.0, sl=SL_Z1, mst=0),
    ], [("warehouse", "shop")])


def fork() -> Chain:
    """warehouse -> shop_a, shop_b (два клиента с разными пределами). Коэффициенты 0.2*sqrt(18), 1.8, 2.4."""
    return toy_chain("toy_fork", [
        stage("warehouse", 2, 1, cost=1.0),
        stage("shop_a", 1, 0, cost=2.0, std=3.0, sl=SL_Z1, mst=0),
        stage("shop_b", 3, 0, cost=3.0, std=3.0, sl=SL_Z1, mst=4),
    ], [("warehouse", "shop_b"), ("warehouse", "shop_a")])


def diamond() -> Chain:
    """A -> B, C -> D (ромб); у D спрос со std=3. Коэффициенты A: 0.2*sqrt(18), B: 1.8, C: 2.4, D: 6.6."""
    return toy_chain("toy_diamond", [
        stage("D", 1, 0, cost=4.0, std=3.0, sl=SL_Z1, mst=0),
        stage("B", 2, 1, cost=2.0),
        stage("C", 1, 1, cost=3.0),
        stage("A", 4, 2, cost=1.0),
    ], [("A", "B"), ("A", "C"), ("C", "D"), ("B", "D")])


def net_limit_chain() -> Chain:
    """A (T=1) -> B (T=2, std=2): граница tau_B <= max_time - T = 1 (скрытая граница модели moncayo)."""
    return toy_chain("toy_net_limit", [
        stage("A", 1, 1, cost=1.0),
        stage("B", 2, 0, cost=2.0, std=2.0, sl=0.9, mst=0),
    ], [("A", "B")])


def sol(**stages):
    """sol(a=(si, s), ...) -> {"S": ..., "SI": ...}."""
    return {"S": {k: v[1] for k, v in stages.items()}, "SI": {k: v[0] for k, v in stages.items()}}
