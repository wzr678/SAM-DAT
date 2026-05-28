import torch.optim as optim


def load_scheduler(model_name, model):
    optimizer, scheduler = None, None

    if model_name == 'ours':
        optimizer = optim.AdamW(model.parameters(), lr = 0.0001, weight_decay = 0.00001)
        scheduler = None

    return optimizer, scheduler


