import os
import random
import numpy as np
import torch

""" sSeeding the randomness. """
def seeding(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

""" Create a directory. """
def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

""" Calculate the time taken """
def epoch_time(start_time, end_time):
    interval_sec = end_time - start_time
    elapsed_mins = int(interval_sec / 60)
    elapsed_secs = int(interval_sec - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs
