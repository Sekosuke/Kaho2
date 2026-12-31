import jax
from dataset import *

epochs = 60
lr = 1e-4
w1, w2 = 0., 0.
def model(w1, w2, x):
    return w1 * x[:, 0] + w2 * x[:, 1]

def loss(w1, w2):
    m = model(w1, w2, x)
    return jnp.mean((m - y) ** 2)

def train(w1, w2):
    grad_f = jax.value_and_grad(loss, argnums=(0, 1))

    loss_v, (dw1, dw2) = grad_f(w1, w2)

    w1 = w1 - lr * dw1
    w2 = w2 - lr * dw2

    return w1, w2, loss_v

for i in range(epochs):

    w1, w2, loss_v = train(w1, w2)

    print(f"{i+1}/{epochs}, loss: {loss_v}")
print(w1, w2)
jnp.savez("kanho2.npz", w1=w1, w2=w2)
