"""Demand forecasting and inventory optimization tools (lazy tool imports)."""


def get_planning_tools():
    from analytics_agent.planning.tools import get_planning_tools as get_tools

    return get_tools()


__all__ = ["get_planning_tools"]
