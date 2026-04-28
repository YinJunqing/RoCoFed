import argparse


def _register_synthesis_params(parser):
    parser.add_argument('--img_per_class', type=int, default=10)
    parser.add_argument('--color_ch', type=int, default=3)
    parser.add_argument('--im_dim', type=tuple, default=(32, 32))
    parser.add_argument('--train_init', type=bool, default=True)
    parser.add_argument('--train_batch_size', type=int, default=32)
    parser.add_argument('--train_syn_lr', type=float, default=1.0)
    parser.add_argument('--train_syn_momentum', type=float, default=0.5)
    parser.add_argument('--train_syn_epochs', type=int, default=500)
    parser.add_argument('--dsa', type=bool, default=True)
    parser.add_argument('--syn_visualization', type=bool, default=False)
    parser.add_argument('--syn_delta', type=int, default=5)


def _register_server_training_params(parser):
    parser.add_argument('--server_epochs', type=int, default=200)
    parser.add_argument('--lr_decay_round', type=int, default=0)
    parser.add_argument('--local_lr', type=float, default=0.02)
    parser.add_argument('--local_lr_decay', type=float, default=0.99)
    parser.add_argument('--decay_step', type=int, default=1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0.0005)


def _register_te_agg_params(parser):
    parser.add_argument('--ratio_elite', type=float, default=0.3)
    parser.add_argument('--ratio_candidate', type=float, default=0.7)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=5.0)
    parser.add_argument('--weight1', type=float, default=1)
    parser.add_argument('--weight2', type=float, default=1)
    parser.add_argument('--weight3', type=float, default=1)


def _build_parser():
    parser = argparse.ArgumentParser()
    _register_synthesis_params(parser)
    _register_server_training_params(parser)
    _register_te_agg_params(parser)
    return parser


parser = _build_parser()
RoCoFed_related_params, _ = parser.parse_known_args()
RoCoFed_params = vars(RoCoFed_related_params)
