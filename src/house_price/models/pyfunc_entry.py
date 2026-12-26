"""Entry point for MLflow "models from code".

MLflow saves this file with the model and runs it at load time to get the model object,
instead of unpickling one (pickle can execute arbitrary code on load).
"""

import mlflow

from house_price.models.pyfunc import PricePyfunc

mlflow.models.set_model(PricePyfunc())
