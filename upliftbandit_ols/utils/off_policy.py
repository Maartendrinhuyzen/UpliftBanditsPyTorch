class DM:
    def __call__(self, reward, **kwargs):
        return reward


class IPS:
    def __call__(self, reward, logged_prob, mode=None, **kwargs):
        if mode == "train":
            return (reward) / logged_prob
        elif mode == "eval":
            return reward


class DR:
    def __call__(self, reward, q_logged, logged_prob, q_chosen=None, mode=None, **kwargs):
        correction = (reward - q_logged) / logged_prob
        if mode == "train":
            return q_logged + correction
        elif mode == "eval":
            return q_chosen + correction


# class DR_CATE:
#     def __call__(self, reward, q_pred, q_cate, logged_prob, **kwargs):
#         return q_cate + (reward - q_pred) / logged_prob


class OffPolicyEstimator:

    def __init__(self, method: str):
        self.op_estimators = {"dm": DM(), "ips": IPS(), "dr": DR()}
        self.op_estimator = self.op_estimators[method]
        self.mode = "train"

    def train(self):
        self.mode = "train"

    def eval(self):
        self.mode = "eval"

    def __call__(self, **kwargs):
        estimate = self.op_estimator(**kwargs, mode=self.mode)
        return estimate
