import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, '..'))
import os
import torch
import argparse
from gyroatt.GyroAttention import GyroAttMamem
from utils.GetMamem import get_all_dataloader
from utils.functions import trainNetwork, save_res



def main():
    # spd_metric, power, activation_power = config_tuple

    spd_metric, power, activation_power = "LCM", 0.75, 0.75
    res = torch.zeros(11, 5)
    for i in range(1):
        torch.manual_seed(42)
        for j in range(1):
            ap = argparse.ArgumentParser()
            ap.add_argument('--repeat', type=int, default=0, help='No.xxx repeat for training model.')
            ap.add_argument('--sub', type=int, default=i + 11, help='Subject xx you want to train.')
            ap.add_argument('--lr', type=float, default=1e-2, help='Learning rate.')
            ap.add_argument('--wd', type=float, default=1e-2, help='Weight decay.')
            ap.add_argument('--iterations', type=int, default=150, help='Number of training iterations')
            ap.add_argument('--epochs', type=int, default=2, help='Number of epochs for split EEG signals.')
            ap.add_argument('--bs', type=int, default=64, help='batch size.')
            ap.add_argument('--model_path', type=str, default='../checkpoint/mamem/vis',
                            help='Name of saving model set folder.')
            ap.add_argument('--data_path', type=str, default='C:/deeplearning/data/MAMEM',
                            help='Name of data set folder.')
            ap.add_argument('--res_path', type=str, default='../result/mamem/vis.',
                            help='data path')
            ap.add_argument('--optim', type=str, default='radam', help='Optimization method.')
            ap.add_argument('--spd_metric', type=str, default=spd_metric, help='SPD metric.')
            ap.add_argument('--in_size', type=int, default=21, help='Dimension of covariance')
            ap.add_argument('--p', type=int, default=9, help='Dimension of the linear space')
            ap.add_argument('--drop_out', type=float, default=0, help='')
            ap.add_argument('--linear_weight', type=int, default=0.2)
            ap.add_argument('--power', type=float, default=power, help='Power of the FC')
            ap.add_argument('--activation_func', type=str, default="power",
                            help='Choosing the activation function')
            ap.add_argument('--activation_power', type=int, default=activation_power,
                            help='If choosing the power as the activation function, set the power')
            ap.add_argument("--scoring_metric", choices=["acc", "auc"], default="acc", help="performance_metric")
            ap.add_argument("--classifier", type=str, default="Pow_Log", help="")
            args, unknown = ap.parse_known_args()

            trainLoader, validLoader, testLoader = get_all_dataloader(args)

            # net = GyroPSPDAttMamem(args).cpu()
            net = GyroAttMamem(args).cpu()
            if not os.path.exists(args.res_path):
                os.makedirs(args.res_path)
            final_path = os.path.join(args.res_path,
                                      f'{args.spd_metric}_{args.power}_{args.activation_func}{args.activation_power}_'
                                      f'epochs{args.epochs}_lr{args.lr}_wd{args.wd}.txt')

            acc = trainNetwork(net, trainLoader, validLoader, testLoader, args)
            res[i, j] = acc * 100
            print(f'{acc * 100:.2f}')
            print(acc)
            print(f'{spd_metric}_power{power}_activation_power{activation_power}res:{res}')
            save_res(res, final_path)


if __name__ == "__main__":
    main()
