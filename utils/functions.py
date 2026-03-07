import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score as ras
import numpy as np

sys.path.append("..")

import torch
from torch.optim import Adadelta, Adam, RAdam, NAdam

import torch
from torch.optim import Adadelta, Adam


def select_optimizer(model_parameters, optimizer_name, lr=1e-3, weight_decay=0):

    optimizer_name = optimizer_name.lower()
    # print(optimizer_name)
    model_parameters = [p for p in model_parameters if p.requires_grad]
    if optimizer_name == 'radam' and RAdam is not None:
        return RAdam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adadelta':
        return Adadelta(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adam':
        return Adam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'nadam' and NAdam is not None:
        return NAdam(model_parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}.")


def generate_model_path(args):
    filename = (f'repeat{args.repeat}_sub{args.sub}_{args.spd_metric}_{args.classifier}_'
                f'activation_func_{args.activation_func}{args.activation_power}_'
                f'insize{args.in_size}_pdim{args.p}_epochs{args.epochs}_lr{args.lr}_wd{args.wd}_'
                f'fc_power{args.power}_fc_weight{args.linear_weight}.pt')

    return filename


def testNetwork(net, testloader):
    net.eval()
    acc, test_len = 0, 0
    for xb, yb in testloader:
        with torch.no_grad():
            test_len += yb.shape[0]
            pred = net(xb)
            acc += (torch.max(pred, 1).indices == yb).sum().item()
            # if torch.argmax(softmax(pred)) == yb:
            #     acc += 1

    return acc / test_len


def testNetwork_auc(net, testloader):
    net.eval()
    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    for xb, yb in testloader:
        with torch.no_grad():
            pred = net(xb)
            y_pred = torch.cat((y_pred, pred[:, 1]), 0)
            y_true = torch.cat((y_true, yb), 0)

    return ras(y_true.detach().numpy(), y_pred.detach().numpy())


def Network_acc(net, loader):
    net.eval()
    acc = 0
    softmax = nn.Softmax(dim=1)
    for xb, yb in loader:
        with torch.no_grad():
            pred = net(xb)
            if torch.argmax(softmax(pred)).item() == yb:
                acc += 1

    return acc / len(loader)


def Network_auc(net, loader):
    net.eval()
    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    for xb, yb in loader:
        with torch.no_grad():
            pred = net(xb)
            y_pred = torch.cat((y_pred, pred[:, 1]), 0)
            y_true = torch.cat((y_true, yb), 0)

    return ras(y_true.detach().numpy(), y_pred.detach().numpy())


def save_res(res, res_path):
    res = res.numpy()
    mean = np.mean(res).item()
    std = np.std(res, axis=1, ddof=0).mean()
    mean_st = [f'{x:.4f}' for x in np.mean(res, axis=1).tolist()]
    std_st = [f'{x:.4f}' for x in np.std(res, axis=1, ddof=0).tolist()]
    print(f"mean:{mean:.2f}\tstd:{std:.2f}")
    header_info = 'Mean: {:.4f}\t'.format(mean) + 'Std: {:.4f}\n'.format(std) \
                  + f'St.Mean: {", ".join(mean_st)}\n' + f'St.Std:  {", ".join(std_st)}\n'

    np.savetxt(res_path, res, fmt='%.4f', comments='', delimiter='\t', header=header_info)


def trainNetwork(net, trainloader, validloader, testloader, args):
    softmax = nn.Softmax(dim=1)
    CE = nn.CrossEntropyLoss()
    # 优化器初始化

    optimizer = select_optimizer(net.parameters(), args.optim, lr=args.lr, weight_decay=args.wd)
    bestLoss = 1e10
    test_metric = 0
    for ite in range(args.iterations):

        net.train()
        acc_val, acc_tr, tr_len, val_len, TL, train_loss = 0, 0, 0, 0, 0, 0
        for xb, yb in trainloader:
            tr_len += yb.shape[0]
            out = net(xb)
            loss = CE(out, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            acc_tr += (torch.max(out, 1).indices == yb).sum().item()
            train_loss += loss.item() * yb.shape[0]
        net.eval()
        for xb, yb in validloader:
            val_len += yb.shape[0]
            with torch.no_grad():
                out = net(xb)
                # if torch.argmax(softmax(out)) == yb:
                #     acc_val += 1
                acc_val += (torch.max(out, 1).indices == yb).sum().item()
                TL += CE(out, yb).item() * yb.shape[0]

        if TL < bestLoss:
            if not os.path.exists(args.model_path):
                os.makedirs(args.model_path)
            bestLoss = TL
            final_path = generate_model_path(args)
            final_path = os.path.join(args.model_path, final_path)
            torch.save(net, final_path)
            testnet = torch.load(final_path)
            if args.scoring_metric == 'acc':
                test_metric = testNetwork(testnet, testloader)
            elif args.scoring_metric == 'auc':
                test_metric = testNetwork_auc(testnet, testloader)
        # if ite % 10 == 0:

        # condition1 = [c.detach().cpu().numpy() for c in net.condition1]  # 转换为列表形式
        # condition2 = [c.detach().cpu().numpy() for c in net.condition2]  # 同上
        #
        # # 分类 condition1
        # condition1_less_100 = sum(np.sum(c < 100) for c in condition1)
        # condition1_100_1000 = sum(np.sum((c >= 100) & (c < 1000)) for c in condition1)
        # condition1_1000_5000 = sum(np.sum((c >= 1000) & (c < 5000)) for c in condition1)  # 新增区间
        # condition1_5000_10000 = sum(np.sum((c >= 5000) & (c < 10000)) for c in condition1)  # 修正逻辑
        # condition1_greater_10000 = sum(np.sum(c >= 10000) for c in condition1)  # 新增区间
        #
        # # 分类 condition2
        # condition2_less_100 = sum(np.sum(c < 100) for c in condition2)
        # condition2_100_1000 = sum(np.sum((c >= 100) & (c < 1000)) for c in condition2)
        # condition2_1000_5000 = sum(np.sum((c >= 1000) & (c < 5000)) for c in condition2)  # 新增区间
        # condition2_5000_10000 = sum(np.sum((c >= 5000) & (c < 10000)) for c in condition2)  # 修正逻辑
        # condition2_greater_10000 = sum(np.sum(c >= 10000) for c in condition2)  # 新增区间
        #
        # # 每 10 个 epoch 打印一次条件数统计
        # if ite % 10 == 0:
        #     print(
        #         f'第 {ite + 1} 轮训练/{args.iterations} '
        #         f'训练损失: {train_loss / tr_len:.4f} 训练准确率: {acc_tr / tr_len:.4f} '
        #         f'验证损失: {TL / val_len:.4f} 验证准确率: {acc_val / val_len:.4f} '
        #         f'测试 {args.scoring_metric}: {test_metric:.4f}\n'
        #         f'条件数1 (<100): {condition1_less_100}, '
        #         f'条件数1 (100-1000): {condition1_100_1000}, '
        #         f'条件数1 (1000-5000): {condition1_1000_5000}, '
        #         f'条件数1 (5000-10000): {condition1_5000_10000}, '
        #         f'条件数1 (>=10000): {condition1_greater_10000}\n'
        #         f'条件数2 (<100): {condition2_less_100}, '
        #         f'条件数2 (100-1000): {condition2_100_1000}, '
        #         f'条件数2 (1000-5000): {condition2_1000_5000}, '
        #         f'条件数2 (5000-10000): {condition2_5000_10000}, '
        #         f'条件数2 (>=10000): {condition2_greater_10000}'
        #     )
        #
        # # 清空 condition 统计信息
        # net.condition1.clear()
        # net.condition2.clear()

        print(
            f'epoch:{ite + 1:03d}/{args.iterations} '
            f'train_loss:{train_loss / tr_len:.4f} train_acc:{acc_tr / tr_len:.4f} '
            f'val_loss:{TL / val_len:.4f} val_acc:{acc_val / val_len:.4f} '
            f'test_{args.scoring_metric}:{test_metric:.4f}')

    return test_metric
