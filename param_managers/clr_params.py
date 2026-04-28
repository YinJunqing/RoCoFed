import argparse


def _register_run_params(parser):
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--resume_name', type=str, default=None)
    parser.add_argument('--resume_epoch', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='saved_results/tcl/tcl_latest.pt')


def _register_batch_norm_params(parser):
    parser.add_argument('--syncbn', type=bool, default=True)


def _register_data_params(parser):
    parser.add_argument('--whole_dataset', type=bool, default=False)
    parser.add_argument('--pin_memory', type=bool, default=False)
    parser.add_argument('--test_resized_crop', type=bool, default=False)
    parser.add_argument('--num_workers', type=int, default=0)


def _register_model_params(parser):
    parser.add_argument('--arch', type=str, default='simclr')
    parser.add_argument('--feat_dim', type=int, default=256)
    parser.add_argument('--img_size', type=int, default=32)
    parser.add_argument('--temp', type=float, default=0.25)
    parser.add_argument('--mixup_alpha', type=float, default=1.0)


def _register_augmentation_params(parser):
    parser.add_argument('--resized_crop_scale', type=float, default=0.2)


def _register_optimization_params(parser):
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--acc_grd_step', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--learning_eta_min', type=float, default=0.01)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--weight_decay', type=float, default=0.001)
    parser.add_argument('--max_lr', type=float, default=0.03)
    parser.add_argument('--min_lr', type=float, default=0.001)
    parser.add_argument('--step_lr', type=bool, default=False)
    parser.add_argument('--lr_decay_gamma', type=float, default=0.1)
    parser.add_argument('--lr_decay_milestone', nargs='+', type=int, default=[60, 80])
    parser.add_argument('--lr_decay_begin_rnd', type=int, default=1)
    parser.add_argument('--lr_decay_end_rnd', type=int, default=50)


def _register_rectification_params(parser):
    parser.add_argument('--sep_gmm', type=bool, default=False)
    parser.add_argument('--scale1', type=float, default=0.0)
    parser.add_argument('--scale2', type=float, default=0.3)
    parser.add_argument('--reassign', type=int, default=1)


def _register_loss_params(parser):
    parser.add_argument('--cls_loss_weight', type=float, default=1.0)
    parser.add_argument('--align_loss_weight', type=float, default=1.0)
    parser.add_argument('--ent_loss_weight', type=float, default=1.0)
    parser.add_argument('--ne_loss_weight', type=float, default=1.0)


def _build_parser():
    parser = argparse.ArgumentParser()
    _register_run_params(parser)
    _register_batch_norm_params(parser)
    _register_data_params(parser)
    _register_model_params(parser)
    _register_augmentation_params(parser)
    _register_optimization_params(parser)
    _register_rectification_params(parser)
    _register_loss_params(parser)
    return parser


parser = _build_parser()
clr_related_params, _ = parser.parse_known_args()
hyper_params = vars(clr_related_params)
