import random

N = 10000

x = [[float(random.randint(0, 100)), float(random.randint(0, 100))] for _ in range(N)]
y = [a + b for a, b in x]

x_str = ",\n    ".join(str(row) for row in x)

content = f"""import jax.numpy as jnp

x = jnp.array([
    {x_str}
])

y = jnp.array({y})
"""

with open("dataset.py", "w", encoding="utf-8") as f:
    f.write(content)