import mlflow
from typing import Literal, Dict, Any, Union, List

# from torchmab.utils.agent import MABAgent


class Metric:
    def __init__(self, name: str, value: float):
        self.name = name
        self.history = [value]

    def update(self, value):
        self.history.append(value)

    def average(self) -> float:
        return sum(self.history) / (len(self.history) + 1)

    def latest(self) -> float:
        return self.history[-1]

    def __len__(self) -> int:
        return len(self.history)

    def total(self) -> float:
        return sum(self.history)


class Metrics:
    def __init__(self):
        self._metrics = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self._metrics:
                # Create the metric with an empty history, then add first value
                metric = Metric(k, 0)
                metric.history.clear()
                metric.update(v)
                self._metrics[k] = metric
            else:
                self._metrics[k].update(v)

    def get_all(self, reducer: Literal["average", "latest", "all"] = "average") -> Dict[str, Any]:
        if reducer == "average":
            return {k: m.average() for k, m in self._metrics.items()}
        elif reducer == "latest":
            return {k: m.latest() for k, m in self._metrics.items()}
        elif reducer == "all":
            return {k: m.history for k, m in self._metrics.items()}
        else:
            raise ValueError(f"Unknown reducer: {reducer}")

    def get(
        self, name: str, reducer: Literal["average", "latest", "all", "total"] = "average"
    ) -> Union[float, List[float]]:
        metric = self._metrics.get(name)
        if metric is None:
            return 0

        if reducer == "average":
            return self._metrics[name].average()
        elif reducer == "latest":
            return self._metrics[name].latest()
        elif reducer == "all":
            return self._metrics[name].history
        elif reducer == "total":
            return self._metrics[name].total()
        else:
            raise ValueError(f"Unknown reducer: {reducer}")

    def reset(self):
        self._metrics.clear()


class MlflowLogger:
    def __init__(self, seed: int, mlflow_name="experiment"):
        self.preprefix = ""
        # if kwargs[test]:
        #     mlflow.set_experiment("Test")
        # else:
        if mlflow.active_run() is None:
            mlflow.set_experiment(f"{mlflow_name}-seed {seed}-Training")

    def start_run(self):
        return mlflow.start_run()

    def end_run(self):
        mlflow.end_run()

    def log_params(self, dct):
        for k, v in dct.items():
            mlflow.log_param(k, v)

    def log_metrics(
        self, metrics: Metrics, step: int = None, reducer: str = "average", prefix: str = ""
    ):
        values = metrics.get_all(reducer)
        for k, v in values.items():
            mlflow.log_metric(f"{self.preprefix}{prefix}{k}", v, step=step)
        values = metrics.get_all("latest")
        for k, v in values.items():
            mlflow.log_metric(f"latest-{prefix}{k}", v, step=step)
