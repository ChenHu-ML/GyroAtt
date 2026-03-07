import os
import torch
import argparse
from gyroatt.GyroAttention import GyroAttBCICha
from utils.GetBCIcha import get_all_dataloader
from utils.functions import trainNetwork, save_res

a = [7, 7, 8, 5, 3, 8, 4, 2, 8, 6, 4, 5, 7, 8, 4, 2, ]


def main():
    pdim, power, nonlinear_power = 8, 0.5, 0.25
    # torch.manual_seed(3407)
    name = [2, 6, 7, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 24, 26]
    # pdim = [9, 9, 9, 4, 8, 6, 7, 7, 7, 4, 10, 8, 3, 5, 7, 2, ]

    ap = argparse.ArgumentParser()
    ap.add_argument('--repeat', type=int, default=0, help='No.xxx repeat for training model.')
    ap.add_argument('--sub', type=int, default=name[2], help='Subject xx you want to train.')
    ap.add_argument('--lr', type=float, default=1e-3, help='Learning rate.')
    ap.add_argument('--wd', type=float, default=5e-1, help='Weight decay.')
    ap.add_argument('--iterations', type=int, default=130, help='Number of training iterations')
    ap.add_argument('--epochs', type=int, default=3, help='Number of epochs for split EEG signals.')
    ap.add_argument('--bs', type=int, default=30, help='batch size.')
    ap.add_argument('--model_path', type=str, default='../checkpoint/bcicha/vis/',
                    help='Name of saving model set folder.')
    ap.add_argument('--data_path', type=str, default='C:/deeplearning/data/BCICha',
                    help='Name of data set folder.')
    ap.add_argument('--res_path', type=str, default=f'../result/BCICha/spd-10-times/',
                    help='data path')
    ap.add_argument('--optim', type=str, default="radam", help='Optimization method.')
    ap.add_argument('--spd_metric', type=str, default="LEM", help='SPD metric.')
    ap.add_argument('--drop_out', type=float, default=0.1, help='')
    ap.add_argument('--in_size', type=int, default=19, help='Dimension of covariance')
    ap.add_argument('--p', type=int, default=pdim, help='Dimension of the linear space')
    ap.add_argument('--linear_weight', type=float, default=0.01)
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
    print(f'{auc * 100:.2f}')
    print(auc)


if __name__ == "__main__":
    main()
