# Pipeline entry points

`python -m ml_platform.pipeline` runs dataset preparation then training in a local process. It is intentionally not an automatic production-promotion command: evaluation, configured quality gates, and explicit promotion are required separately. Kubeflow and Airflow assets invoke the same package entry points.
