import os
import torch
import argparse
from gyroatt.GyroAttention import GyroAttBCICha
from utils.GetBCIcha import get_all_dataloader
from utils.functions import trainNetwork, save_res
import hydra
from omegaconf import DictConfig, OmegaConf
from multiprocessing import Pool, cpu_count, current_process
from tqdm import tqdm

a = [7, 7, 8, 5, 3, 8, 4, 2, 8, 6, 4, 5, 7, 8, 4, 2, ]


def wrapper(config_tuple):
    repeat, in_size, pdim, power, nonlinear_power, spd_metric, w, lr, wd = config_tuple
    # print(f"in_size: {},pdim:{p}")
    process_name = current_process().name
    print(f"Running on {process_name}")
    name = [2, 6, 7, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 26]
    # pdim = [9, 9, 9, 4, 8, 6, 7, 7, 7, 4, 10, 8, 3, 5, 7, 2, ]
    res = torch.zeros(16, 10)
    for i in range(16):
        # torch.manual_seed(3407)
        for j in range(10):
            ap = argparse.ArgumentParser()
            ap.add_argument('--repeat', type=int, default=repeat, help='No.xxx repeat for training model.')
            ap.add_argument('--sub', type=int, default=name[i], help='Subject xx you want to train.')
            ap.add_argument('--lr', type=float, default=lr, help='Learning rate.')
            ap.add_argument('--wd', type=float, default=wd, help='Weight decay.')
            ap.add_argument('--iterations', type=int, default=130, help='Number of training iterations')
            ap.add_argument('--epochs', type=int, default=3, help='Number of epochs for split EEG signals.')
            ap.add_argument('--bs', type=int, default=30, help='batch size.')
            ap.add_argument('--model_path', type=str, default='../checkpoint/bcicha/',
                            help='Name of saving model set folder.')
            ap.add_argument('--data_path', type=str, default='C:/deeplearning/data/BCICha',
                            help='Name of data set folder.')
            ap.add_argument('--res_path', type=str, default=f'../result/BCICha/spd-10-times/',
                            help='data path')
            ap.add_argument('--optim', type=str, default="radam", help='Optimization method.')
            ap.add_argument('--spd_metric', type=str, default=spd_metric, help='SPD metric.')
            ap.add_argument('--drop_out', type=float, default=0.1, help='')
            ap.add_argument('--in_size', type=int, default=in_size, help='Dimension of covariance')
            ap.add_argument('--p', type=int, default=pdim, help='Dimension of the linear space')
            ap.add_argument('--linear_weight', type=int, default=w)
            ap.add_argument('--power', type=float, default=power, help='Power of the FC')
            ap.add_argument('--activation_func', type=str, default="power",
                            help='Choosing the activation function')
            ap.add_argument('--activation_power', type=int, default=nonlinear_power,
                            help='If choosing the power as the activation function, set the power')
            ap.add_argument("--scoring_metric", choices=["acc", "auc"], default="auc", help="performance_metric")
            ap.add_argument("--classifier", type=str, default="power_Log", help="")
            # ap.add_argument("--dim1", type=int, default=dim1, help="")
            args, unknown = ap.parse_known_args()

            trainLoader, validLoader, testLoader = get_all_dataloader(args)
            net = GyroAttBCICha(args).cpu()
            if not os.path.exists(args.res_path):
                os.makedirs(args.res_path)
            final_path = os.path.join(args.res_path,
                                      f'pdim{pdim}linear_weight{args.linear_weight:.2f}_{args.in_size:02d}_'
                                      f'{args.classifier}_{args.spd_metric}_power{args.power:.2f}_nonlinear_'
                                      f'power{args.activation_power:.2f}'
                                      f'_epochs{args.epochs}_lr{args.lr}_wd{args.wd}.txt')
            auc = trainNetwork(net, trainLoader, validLoader, testLoader, args)
            res[i, j] = auc * 100
            print(f'{auc * 100:.2f}')
            print(auc)
            # print(f'{spd_metric}_power{power}_activation_power{activation_power}res:{res}')
            print(f'{args.in_size:02d}_epochs{args.epochs}res:{res}')
            save_res(res, final_path)


# @hydra.main(config_path="../conf/", config_name="mamem.yaml")
# def main(cfg: DictConfig) -> None:
#     # print(f"spd_mode: {cfg.spd_mode}, lr: {cfg.lr}")
#     print("C", OmegaConf.to_yaml(cfg))
#     configs_to_run = [
#         (m, p, d) for m in cfg.spd_mode for p in cfg.power for d in cfg.activation_power
#     ]
#
#     num_cores = cpu_count()
#     print(num_cores)
#     num_processes = min(num_cores, len(configs_to_run))
#     with Pool(num_processes) as pool:
#         pool.map(wrapper, configs_to_run)
#
#
# if __name__ == "__main__":
#     main()

@hydra.main(config_path="../conf/", config_name="bcicha.yaml", version_base=None)
def main(cfg: DictConfig) -> None:
    configs_to_run = [
        (repeat, in_size, pdim, power, nonlinear_power, spd_metric, w, lr, wd) for repeat in cfg.repeat for in_size in
        cfg.in_size for lr in cfg.lr for wd in cfg.wd
        for pdim in
        cfg.p for nonlinear_power in cfg.nonlinear_power for power in cfg.power
        for spd_metric in cfg.spd_metric for w in cfg.w
    ]

    print(len(configs_to_run))
    print(configs_to_run)
    C = 1
    for j in range(0, len(configs_to_run), C):
        # 选取当前批次的配置
        batch_configs_to_run = configs_to_run[j:j + C]

        # 获取当前批次的配置数量, 如果不足C个, 就用实际的数量
        num_processes = min(len(batch_configs_to_run), C)
        print(batch_configs_to_run)
        with Pool(num_processes) as pool:  # 使用对应数量的进程运行
            pool.map(wrapper, batch_configs_to_run)


if __name__ == "__main__":
    main()
