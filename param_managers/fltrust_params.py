import argparse

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--iid', type=int, default=1, choices=[0, 1])
parser.add_argument('--pub_size', type=int, default=100)
parser.add_argument('--alpha', type=float, default=1)
fltrust_params, _ = parser.parse_known_args()
