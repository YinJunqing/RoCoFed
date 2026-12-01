import argparse

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--n_clients', type=int, default=250, choices=[250, 50, 20], 
                    help='total clients for cifar10, cifar100, tinyimagenet')
parser.add_argument('--n_participants', type=int, default=50, choices=[50, 50, 20], 
                    help='participant clients per round for cifar10, cifar100, tinyimagenet')
parser.add_argument('--device', type=str, default='cuda:2')
parser.add_argument('--device_ids', type=str, default='2')
parser.add_argument('--defense_method', type=str, default='RoCoFed',
                    choices=['avg', 'bulyan', 'multi_krum', 'trimmed_mean',
                             'fltrust', 'FedRoLA_LASI', 'FedRoLA_PCSI',
                             'lasa', 'DP_BREM', 'RoCoFed', 'BANT', 'FedLAW'])
parser.add_argument('--data_attack_method', type=str, default='Static_LabFlp',
                    choices=['Static_LabFlp', 'Dynamic_LabFlp', 'Random_Noise', 'FADP'])
parser.add_argument('--model_attack_method', type=str, default='min_sum',
                    choices=['none', 'mpaf', 'lie', 'Fang', 'min_max', 'min_sum',
                             'AMA', 'Static_opt', 'Dynamic_opt', 'tamp'])
_tamp = parser.add_argument_group('TAMP (Stage 2)')
_tamp.add_argument('--tamp_steps', type=int, default=5)
_tamp.add_argument('--tamp_real_batch_size', type=int, default=64)
_tamp.add_argument('--tamp_proxy_batch_size', type=int, default=64)
_tamp.add_argument('--tamp_lambda_data', type=float, default=1.0)
_tamp.add_argument('--tamp_lambda_feature', type=float, default=1.0)
_tamp.add_argument('--tamp_lambda_behavior', type=float, default=1.0)
_tamp.add_argument('--tamp_lr', type=float, default=1e-4,
                   help='TAMP-only SGD learning rate; None explicitly inherits normal local LR')
_tamp.add_argument('--tamp_step_budget_ratio', type=float, default=None,
                   help='optional TAMP-only total SGD-step-length budget / clean parameter-update norm')
_tamp.add_argument('--tamp_proxy_dir', type=str, default=None,
                   help='private client syn_data directory for the matching Stage 1 run')
_tamp.add_argument('--tamp_share_proxy', action='store_true',
                   help='share clean proxy data among selected malicious clients')
parser.add_argument('--attack_mode', type=str, default='fix_frequency', 
                    choices=['none', 'fix_frequency', 'ratio'])
parser.add_argument('--attack_frequency', type=int, default=1, 
                    help='launch attack every {attack_frequency} rounds')
parser.add_argument('--mal_ratio', type=float, default=0.5)
parser.add_argument('--attacker_knowledge', type=str, default='agr_updates', 
                    choices=['agr_updates', 'agr_only', 'updates_only', 'agnostic'])

parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--total_rounds', type=int, default=410)
parser.add_argument('--print_eval_step', type=int, default=1)
parser.add_argument('--record_net_step', type=int, default=100)
parser.add_argument('--warmup_rounds', type=float, default=0.5)
parser.add_argument('--lr_decay', type=float, default=0.998)

parser.add_argument('--reuse_synthetic_data', type=bool, default=False)
parser.add_argument('--reuse_global_model', type=bool, default=False)
parser.add_argument('--MIN_SAMPLES_THRESHOLD', type=int, default=32)
parser.add_argument('--stage_num', type=int, default=2)
parser.add_argument('--Ablation_type', type=str, default='none', 
                    choices=['w.AT-SYN', 'unrevise', 'none'])
# Stage-1 adaptive attack; defaults leave all existing attacks unchanged.
parser.add_argument('--fadp_steps', type=int, default=10)
parser.add_argument('--fadp_lr', type=float, default=0.01)
parser.add_argument('--fadp_lambda_feat', type=float, default=1.0)
parser.add_argument('--fadp_lambda_pres', type=float, default=1.0)
parser.add_argument('--fadp_proto_cap_per_class', type=int, default=32)
parser.add_argument('--fadp_microbatch_size', type=int, default=64)
parser.add_argument('--fadp_use_aug', action='store_true', default=False)
common_params, _ = parser.parse_known_args()
