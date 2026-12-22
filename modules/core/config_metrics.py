"""METRICS_ENABLED: serve GET /metrics for Prometheus (``modules/monitoring/prometheus.py``).

Kept out of config.py, which is at its module-length limit.
"""

from modules.core import config_paths

#: Off by default. On, the route asks for API_KEY as /status does.
METRICS_ENABLED = config_paths.bool_env("METRICS_ENABLED", False)
