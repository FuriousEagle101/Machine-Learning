# Note to future Luke: This won't run on our laptop because it doesn't have a NVIDIA GPU. Run it on Google Colab.

%env CUDA_LAUNCH_BLOCKING=1

# Generate all polygons, then refine. (Colour is the colour of the central pixel of each polygon. (Not random.))
# Parameters = c_x, c_y, w, h (uses half-height/width)

import numpy as np
from PIL import Image
import random
import matplotlib.pyplot as plt
import math
import torch

#temp code for colab
import requests
from io import BytesIO
from torchvision import transforms

# global variables
polygons = 200 # max = 10,000
sample_size = 1
num_mutations = 50
generations = 100
img_dim = 256

# Desmos = 512 x 512 = r"C:\Users\HP\Pictures\Desmos logo.png"
# Luke = 2208 x 2209 = r"C:\Users\HP\Pictures\Profile Picture.jpg"
# Mandelbrot set = 800 x 800 = r"C:\Users\HP\Git Repositories\Desmos\Images\Mandelbrot Set 2.0.png" ### Doesn't work for some reason

#temp code for colab
url = "https://platform.polygon.com/wp-content/uploads/sites/2/2024/09/phb-2024-cover.jpeg?quality=90&strip=all&crop=0,11.83291422185,100,76.334171556301"
response = requests.get(url)
img = Image.open(BytesIO(response.content))

#real code to be put back later
#img = Image.open(r"C:\Users\HP\Pictures\Profile Picture.jpg")

img = img.resize((img_dim, img_dim), resample=Image.LANCZOS)
img = transforms.functional.pil_to_tensor(img) / 255.0
img = img.permute(1,2,0)
img_np = img.clone()
img_np = img_np.numpy()
H,W,C = img.shape
img = img.to("cuda")

def fitness(pop):
    pop_size, polygons, _ = pop.shape

    x0 = ((pop[:, :, 0] - pop[:, :, 2]) * W).clamp(0, W-1).long()
    x1 = ((pop[:, :, 0] + pop[:, :, 2]) * W).clamp(0, W-1).long() + 1
    y0 = ((pop[:, :, 1] - pop[:, :, 3]) * H).clamp(0, H-1).long()
    y1 = ((pop[:, :, 1] + pop[:, :, 3]) * H).clamp(0, H-1).long() + 1

    cxW = (pop[:, :, 0] * W).clamp(0, W-1).long()
    cyH = (pop[:, :, 1] * H).clamp(0, H-1).long()

    colours = img[cyH, cxW]  # (pop_size, polygons, C)

    out = torch.ones((pop_size, H, W, C), device=img.device, dtype=img.dtype)

    ys = torch.arange(H, device=img.device).view(1, H, 1)  # (1,H,1)
    xs = torch.arange(W, device=img.device).view(1, 1, W)  # (1,1,W)

    for i in range(polygons):
        # Get bounds for all pop members for polygon i: (pop_size,)
        x0_i = x0[:, i].view(-1, 1, 1)  # (pop_size,1,1)
        x1_i = x1[:, i].view(-1, 1, 1)
        y0_i = y0[:, i].view(-1, 1, 1)
        y1_i = y1[:, i].view(-1, 1, 1)

        # Create mask for pixels inside rectangle per population: (pop_size,H,W)
        mask = (ys >= y0_i) & (ys < y1_i) & (xs >= x0_i) & (xs < x1_i)

        # colours for polygon i: (pop_size, C) -> (pop_size, 1, 1, C)
        colour_i = colours[:, i].view(pop_size, 1, 1, C)

        # Broadcast mask to color dims: (pop_size,H,W,1)
        mask_c = mask.unsqueeze(-1)

        # Assign colours where mask is True
        out = torch.where(mask_c, colour_i, out)

    # Compute difference per population member
    diffs = torch.abs(out - img.unsqueeze(0)).sum(dim=[1,2,3])  # (pop_size,)

    return diffs

def mutate(sol):
    sol_cpy = sol.clone()
    
    frac = math.exp(torch.empty(1).uniform_(-4.8, -1.2).item())
    num_mut = int(polygons * frac)
    
    indices = torch.randperm(len(sol_cpy))[:num_mut]
    noise = (torch.rand(num_mut, 4, device=sol.device) - 0.5) * 0.2
    sol_cpy[indices] += noise

    sol_cpy = sol_cpy.clamp(0, 1)

    new_w = torch.min(torch.min(sol_cpy[:, 2], sol_cpy[:, 0]), 1 - sol_cpy[:, 0])
    new_h = torch.min(torch.min(sol_cpy[:, 3], sol_cpy[:, 1]), 1 - sol_cpy[:, 1])
    sol_cpy[:, 2] = new_w
    sol_cpy[:, 3] = new_h

    areas = sol_cpy[:, 2] * sol_cpy[:, 3]
    order = torch.argsort(-areas)
    return sol_cpy[order]

def display_sol(sol):
    sol = sol.cpu().numpy()
    out = np.ones((H, W, 3))
    x0 = ((sol[:, 0] - sol[:,2]) * W).astype(int)
    x1 = ((sol[:, 0] + sol[:,2]) * W).astype(int) + 1
    y0 = ((sol[:, 1] - sol[:,3]) * H).astype(int)
    y1 = ((sol[:, 1] + sol[:,3]) * H).astype(int) + 1
    cxW = (sol[:, 0] * W).astype(int)
    cxW[cxW == W] = W - 1
    cyH = (sol[:, 1] * H).astype(int)
    cyH[cyH == H] = H - 1
    colours = img_np[cxW, cyH, :]
    for i in range(len(sol)):
        out[x0[i]:x1[i], y0[i]:y1[i]] = colours[i]
    plt.clf()
    plt.imshow(out)
    plt.axis('off')
    plt.pause(0.01)

def evolve(pop):
    scores = fitness(pop)
    _, best_indices = torch.topk(-scores, sample_size, largest=True)
    #best_indices = torch.array(best_indices, dtype=int)
    best_sols = pop[best_indices]
    mutations = [mutate(sol) for sol in best_sols for _ in range(num_mutations)]
    #new_pop = np.array(list(best_sols) + mutations)
    mutations = torch.stack(mutations)  # shape: [sample_size * num_mutations, polygons, 4]
    new_pop = torch.cat([best_sols, mutations], dim=0)
    return new_pop, best_sols[0]

def print_best_desmos(pop):
    pop = pop.cpu().numpy()
    scores = fitness(pop)
    best_index = np.argsort(scores)[0]
    best = pop[best_index]
    cxW = (sol[:, 0] * W).astype(int)
    cxW[cxW == W] = W - 1
    cyH = (sol[:, 1] * H).astype(int)
    cyH[cyH == H] = H - 1
    colours = img_np[cxW, cyH, :]
    P = "P=["
    C = "C=["
    for i in range(len(best)):
        pol = best[i]
        x0 = str(pol[0] - pol[2])
        x1 = str(pol[0] + pol[2])
        y0 = str(-(pol[1] - pol[3]))
        y1 = str(-(pol[1] + pol[3]))
        r, g, b = colours[i] * 255
        P += "polygon(("+x0+","+y0+"),("+x1+","+y0+"),("+x1+","+y1+"),("+x0+","+y1+")),"
        C += "rgb("+str(int(r))+","+str(int(g))+","+str(int(b))+"),"
    P = P[:-1]+"]"
    C = C[:-1]+"]"
    print(P)
    print(C)

# setup
# population[potential solution][polygon][c_x, c_y, w, h] (uses half-height/width) (All values in [0,1])

pop_size = sample_size * num_mutations
pop = torch.rand(pop_size, polygons, 4)
pop[:,:,2:] /= 2 # because only using half height/width
for i in range(pop_size):
    sol = pop[i]
    new_w = torch.minimum(torch.minimum(sol[:, 2], sol[:, 0]), 1 - sol[:, 0]) # adjust w & h so that all rectangles fit
    new_h = torch.minimum(torch.minimum(sol[:, 3], sol[:, 1]), 1 - sol[:, 1])
    sol[:, 2] = new_w
    sol[:, 3] = new_h
    areas = sol[:, 2] * sol[:, 3]
    order = torch.argsort(-areas)
    pop[i] = sol[order]
pop = pop.to("cuda")
# main loop
for gen in range(generations):
    print("gen:", gen)
    pop, best_sol = evolve(pop)
    display_sol(best_sol)
# print final solution
print("H",H,"W",W)
print_best_desmos(pop)
plt.show()