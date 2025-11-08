"""
    This script contains function snippets for different training settings
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from easydict import EasyDict
from visualDet3D.utils.utils import LossLogger
from visualDet3D.utils.utils import compound_annotation
from visualDet3D.networks.utils.registry import PIPELINE_DICT

@PIPELINE_DICT.register_module
def train_mono_detection(data, module:nn.Module,
                     optimizer:optim.Optimizer,
                     writer:SummaryWriter=None, 
                     loss_logger:LossLogger=None, 
                     global_step:int=None,
                     epoch_num:int=None,
                     cfg:EasyDict=EasyDict()):
    optimizer.zero_grad()
    images, P2, labels, bbox2d, bbox_3d, depth = data

    # create compound array of annotation
    max_length = np.max([len(label) for label in labels])
    if max_length == 0:
       return
    annotation = compound_annotation(labels, max_length, bbox2d, bbox_3d, cfg.obj_types) #np.arraym, [batch, max_length, 4 + 1 + 7]

    # Feed to the network
    # module이 detector임.
    # 🔹 MonoWAD_3D는 total_loss와 loss_dict만 반환
    classification_loss, regression_loss, l_proposed, loss_dict = module(
        [images.cuda().float().contiguous(),
         P2.cuda(),
         images.new(annotation).cuda(),
         bbox2d,
         bbox_3d,
         depth.cuda().contiguous()]
    )

    classification_loss = classification_loss.mean()
    regression_loss = regression_loss.mean()

    # total_loss = classification_loss + regression_loss + l_proposed
    if not optimizer is None:
        total_loss = classification_loss + regression_loss + l_proposed

    # 🔹 Logging
    if loss_logger is not None:
        loss_logger.update(loss_dict)
        loss_logger.update({"total_loss": total_loss.detach()})

    # 🔹 Backprop
    if bool(total_loss == 0):
        del total_loss, loss_dict
        return

    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(module.parameters(), cfg.optimizer.clipped_gradient_norm)
    optimizer.step()
    optimizer.zero_grad()

    # classification_loss, regression_loss, l_proposed ,loss_dict = module(
    #         [images.cuda().float().contiguous(), 
    #          P2.cuda(),
    #          labels,
    #          bbox2d,
    #          bbox_3d,
    #          depth.cuda().contiguous()]
    #     )

    # classification_loss = classification_loss.mean()
    # regression_loss = regression_loss.mean()

    # if not loss_logger is None:
    #     # Record loss in a average meter
    #     loss_logger.update(loss_dict)
    # del loss_dict

    # if not optimizer is None:
    #     loss = classification_loss + regression_loss + l_proposed

    # if bool(loss == 0):
    #     del loss, loss_dict
    #     return
    # loss.backward()
    # # clip loss norm
    # torch.nn.utils.clip_grad_norm_(module.parameters(), cfg.optimizer.clipped_gradient_norm)

    # optimizer.step()
    # optimizer.zero_grad()
