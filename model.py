import jax.numpy as jnp

class Kaho2Model:
    def __init__(self, w1, w2):
        self.w1 = w1
        self.w2 = w2

    @classmethod
    def from_pretrained(cls, path="model.npz"):
        data = jnp.load(path)
        return cls(data["w1"], data["w2"])

    def __call__(self, a, b):
        return float(self.w1 * a + self.w2 * b)

if __name__ == "__main__":
    model = Kaho2Model.from_pretrained("kaho2.npz")
    print(round(model(2026, 1), 2))