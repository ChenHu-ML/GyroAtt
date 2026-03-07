import os
import random

import numpy as np
import torch
import torch.utils.data as data


class DatasetRadar(data.Dataset):
    def __init__(self, path, names):
        self._path = path
        self._names = names

    def __len__(self):
        return len(self._names)

    def __getitem__(self, item):
        x = np.load(self._path + self._names[item])
        x = np.concatenate((x.real[:, None], x.imag[:, None]), axis=1).T
        x = torch.from_numpy(x)
        y = int(self._names[item].split('.')[0].split('_')[-1])
        y = torch.from_numpy(np.array(y))
        return x.float(), y.long()


def getAllDataloader(data_path='./data/radar/', bs=64, val_p=0.25, test_p=0.25):
    # 指定运行设备
    dev = torch.device("cpu")
    # 加载数据集
    names = {}
    for filenames in os.walk(data_path):
        names = sorted(filenames[2])
    random.Random().shuffle(names)
    N_val = int(val_p * len(names))
    N_test = int(test_p * len(names))
    N_train = len(names) - N_test - N_val
    train_dataset = DatasetRadar(data_path, names[N_val + N_test:int(N_train*0.05) + N_test + N_val])
    test_dataset = DatasetRadar(data_path, names[:N_test])
    valid_dataset = DatasetRadar(data_path, names[N_test:N_test + N_val])
    # dataset：数据集
    # num_workers：加载子进程的数量
    # pin_memory：是否将数据加载进内存中
    trainloader = data.DataLoader(
        dataset=train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    validloader = data.DataLoader(
        dataset=valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    testloader = data.DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return trainloader, validloader, testloader
