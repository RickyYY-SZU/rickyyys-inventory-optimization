"""Reproduce point and interval metrics on the supplied final four-week holdout."""
import json
from analytics_agent.planning.data import load_demand_split
from analytics_agent.planning.forecast import forecast_demand
from analytics_agent.planning.probabilistic import probability_forecast

actual={(r['category'],r['warehouse_id'],r['week_start']):r['demand_units'] for r in load_demand_split('forecast_actual')}
def metrics(result):
    pairs=[(actual[(r['category'],r['warehouse_id'],r['week_start'])],r) for r in result['rows']]
    covered=[(a,r) for a,r in pairs if r['lower_units'] is not None and r['upper_units'] is not None]
    return {'points':len(pairs),'actual_total':sum(a for a,r in pairs),'forecast_total':sum(r['forecast_units'] for a,r in pairs),
            'wape':round(sum(abs(a-r['forecast_units']) for a,r in pairs)/sum(a for a,r in pairs),6),
            'coverage':round(sum(r['lower_units']<=a<=r['upper_units'] for a,r in covered)/len(covered),6) if covered else None,
            'mean_interval_width':round(sum(r['upper_units']-r['lower_units'] for a,r in covered)/len(covered),4) if covered else None}
print(json.dumps({'baseline':metrics(forecast_demand()),'upgrade':metrics(probability_forecast()),'caveat':'Existing holdout already inspected; not an independent final evaluation. Baseline uses nominal normal interval, upgraded interval uses nominal 95%.'},indent=2))
