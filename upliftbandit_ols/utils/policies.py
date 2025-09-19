import random
import torch


class EpsilonGreedy:
    def __init__(self, epsilon):
        self.epsilon = epsilon

    def __call__(self, scores):
        # Epsilon-greedy selection
        if random.random() < self.epsilon:
            chosen_index = random.randint(0, len(scores) - 1)
        else:
            chosen_index = torch.argmax(scores).item()
        return chosen_index


class Random:
    def __call__(self, scores):
        return random.randint(0, len(scores) - 1)
