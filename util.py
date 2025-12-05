# coding:utf-8
"""
Time: 2022/12/14 16:13
Author: eightyninth
File: util.py
"""
import argparse
import json
import os
import torch
import torch.optim as optim
from easydict import EasyDict


def get_config(config_path):
    config = argparse.ArgumentParser()
    config.add_argument("-c", "--config", default=config_path, help="The Configuration Path")
    args = config.parse_args()
    return args


def process_args(config):
    with open(config.config, "r+") as args:
        args_dict = json.load(args)
    args = EasyDict(args_dict)
    return args


def build_optimizer(config, start_epoch, parameters):
    weight_decay = config.decay
    momentum = config.momentum
    filter_fn = filter(lambda p: p.requires_grad, parameters)

    trained = [{"params": filter_fn, "initial_lr": config.learning_rate}]

    if config.type == "adam":
        optimizer = optim.Adam(trained, lr=config.learning_rate, weight_decay=weight_decay)
    elif config.type == "sgd":
        optimizer = optim.SGD(trained, lr=config.learning_rate, momentum=momentum, weight_decay=weight_decay)
    elif config.type == "rmsprop":
        optimizer = optim.RMSprop(trained, lr=config.learning_rate, weight_decay=weight_decay)
    elif config.type == "adagrad":
        optimizer = optim.Adagrad(trained, lr=config.learning_rate, weight_decay=weight_decay)

    if not config.scheduler or config.scheduler == 'none':
        return None, optimizer
    elif config.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.decay_step,
                                              gamma=config.decay_rate, last_epoch=start_epoch - 1)
    elif config.scheduler == 'cos':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, config.T_max, last_epoch=start_epoch - 1)
    return scheduler, optimizer


def cos_distance(a, b):
    b = b.repeat(a.shape[0], 1)
    return 1 - torch.cosine_similarity(a, b, dim=-1)
