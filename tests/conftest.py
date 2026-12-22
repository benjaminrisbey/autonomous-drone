import torch

# One or a few drones at a time: more threads only get in each other's way.
torch.set_num_threads(1)
