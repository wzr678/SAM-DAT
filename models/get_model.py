from .SAM_DAT import *

def get_model(model_name, dataset_name, kernel_size, ps, k, group_num, emb_dim):

    if model_name == 'ours':
        model = HSI_Classifier(embed_dim=64, img_size=10, num_classes=15)
    else:
        raise KeyError("{} model is not supported yet".format(model_name))

    return model

