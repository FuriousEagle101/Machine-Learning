# Generate all polygons, then refine. (Colour is random as well)
# Parameters = min_x, max_x, min_y, max_y, r, g, b

import numpy as np
from PIL import Image
import random
from multiprocessing import Pool
from functools import partial
import matplotlib.pyplot as plt
import math as m

polygons = 100 # max = 10,000
sample_size = 1
num_mutations = 50
generations = 500
pop_size = sample_size * num_mutations
img_dim = 64

# Desmos = 512 x 512 = r"C:\Users\HP\Pictures\Desmos logo.png"
# Luke = 2208 x 2209 = r"C:\Users\HP\Pictures\Profile Picture.jpg"
# Mandelbrot set = 800 x 800 = r"C:\Users\HP\Git Repositories\Desmos\Images\Mandelbrot Set 2.0.png" ### Doesn't work for some reason
img = Image.open(r"C:\Users\HP\Pictures\Desmos logo.png")
img = img.resize((img_dim, img_dim), resample=Image.LANCZOS)
img = np.array(img) / 255.0
H,W,C = img.shape

def fitness(sol):
    x0 = (sol[:, 0] * W).astype(int)
    x1 = (sol[:, 1] * W).astype(int) + 1
    y0 = (sol[:, 2] * H).astype(int)
    y1 = (sol[:, 3] * H).astype(int) + 1
    colours = sol[:, 4:]
    out = np.ones_like(img)
    for i in range(len(sol)):
        out[x0[i]:x1[i], y0[i]:y1[i]] = colours[i]
    return np.abs(out - img).sum()

def evaluate_population(pool, pop):
    f = partial(fitness)
    scores = pool.map(f, pop)
    return np.array(scores)

def mutate(sol):
    sol_cpy = sol.copy()
    frac = m.exp(np.random.uniform(-4.8, -1.2))
    indices = np.random.choice(len(sol_cpy), int(polygons * frac), replace=False)
    sol_cpy[indices] += (np.random.rand(len(indices), 7) - 0.5) * 0.2
    sol_cpy = np.clip(sol_cpy, 0, 1)
    x0 = np.minimum(sol_cpy[:, 0], sol_cpy[:, 1])
    x1 = np.maximum(sol_cpy[:, 0], sol_cpy[:, 1])
    y0 = np.minimum(sol_cpy[:, 2], sol_cpy[:, 3])
    y1 = np.maximum(sol_cpy[:, 2], sol_cpy[:, 3])
    sol_cpy[:, 0], sol_cpy[:, 1] = x0, x1
    sol_cpy[:, 2], sol_cpy[:, 3] = y0, y1
    areas = np.abs(sol_cpy[:, 1] - sol_cpy[:, 0]) * np.abs(sol_cpy[:, 3] - sol_cpy[:, 2])
    order = np.argsort(-areas)
    return sol_cpy[order]

def display_sol(sol):
    out = np.ones((H, W, 3))
    x0 = (sol[:, 0] * W).astype(int)
    x1 = (sol[:, 1] * W).astype(int) + 1
    y0 = (sol[:, 2] * H).astype(int)
    y1 = (sol[:, 3] * H).astype(int) + 1
    colours = sol[:, 4:]
    for i in range(len(sol)):
        out[x0[i]:x1[i], y0[i]:y1[i]] = colours[i]
    
    plt.clf()
    plt.imshow(out)
    plt.axis('off')
    plt.pause(0.01)

def evolve(pool, pop):
    scores = evaluate_population(pool, pop)
    best_indices = np.argpartition(scores, sample_size)[:sample_size]
    best_indices = np.array(best_indices, dtype=int)
    best_sols = pop[best_indices]
    mutations = [mutate(sol) for sol in best_sols for _ in range(num_mutations)]
    new_pop = np.array(list(best_sols) + mutations)
    return new_pop, best_sols[0]

def print_best(pop):
    scores = np.array([fitness(sol) for sol in pop])
    best_index = np.argsort(scores)[0]
    best = pop[best_index]
    x = "P=["
    y = "C=["
    for pol in best:
        x += "polygon(("+str(pol[0])+","+str(1-pol[2])+"),("+str(pol[1])+","+str(1-pol[2])
        x += "),("+str(pol[1])+","+str(1-pol[3])+"),("+str(pol[0])+","+str(1-pol[3])+")),"
        y += "rgb("+str(255*pol[4])+","+str(255*pol[5])+","+str(255*pol[6])+"),"
    x = x[:-1]+"]"
    y = y[:-1]+"]"
    print(x)
    print(y)

if __name__ == "__main__":
    # population[potential solution][polygon][min_x, max_x, min_y, max_y, r, g, b]
    pop = np.random.rand(pop_size, polygons, 7)
    for i in range(pop_size):
        sol = pop[i]
        x0 = np.minimum(sol[:, 0], sol[:, 1])
        x1 = np.maximum(sol[:, 0], sol[:, 1])
        y0 = np.minimum(sol[:, 2], sol[:, 3])
        y1 = np.maximum(sol[:, 2], sol[:, 3])
        sol[:, 0], sol[:, 1] = x0, x1
        sol[:, 2], sol[:, 3] = y0, y1
        areas = np.abs(sol[:, 1] - sol[:, 0]) * np.abs(sol[:, 3] - sol[:, 2])
        order = np.argsort(-areas)
        pop[i] = sol[order]
    with Pool() as pool:
        for gen in range(generations):
            print("gen:", gen)
            pop, best_sol = evolve(pool, pop)
            display_sol(best_sol)
    print("H",H,"W",W)
    print_best(pop)
    plt.show()