# coding:utf-8
"""
Time: 2022/12/14 16:11
Author: eightyninth
File: main.py
"""
from util import *
from trainer import *


def main():
    # config

    args = get_config("config/hde-405/zero_shot/grape_all_model.json")
    config = process_args(args)
    print(json.dumps(config, indent=4, ensure_ascii=False))

    # trainer
    trainer = Trainer(config)

    if config.training == 1:
        # train
        trainer.train()
    elif config.training == 0:
        trainer.val()
    else:
        trainer.test()


if __name__ == "__main__":
    main()
