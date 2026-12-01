import argparse
from utils.runtime_paths import dataset_root

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100', 'tinyimagenet'])
parser.add_argument('--num_classes', type=int, default=10, choices=[10, 100, 200, 50, 20])
parser.add_argument('--dataset_path', type=str, default=str(dataset_root()))
parser.add_argument('--seed', type=int, default=19491001, choices=[19491001, 302561])
parser.add_argument('--dirichlet_alpha', type=float, default=0.5, choices=[0.5, 0.3, 0.1])
dataset_related_params, _ = parser.parse_known_args()
