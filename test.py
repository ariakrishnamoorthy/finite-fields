import numpy as np
from ann_rewrite import EmbedMLP, grad_check

X = np.array([[0, 1], [2, 2], [3, 5], [1, 0]])   # includes an i == j pair
y = np.array([1, 2, 3, 1])
model = EmbedMLP()
print(model(X).shape)        # should be (4, 8)
grad_check(model, X, y)  