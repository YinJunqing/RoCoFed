import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--n_clients', type=int, default=250, choices=[250, 50, 20], 
                    help='total clients for cifar10, cifar100, tinyimagenet')
parser.add_argument('--n_participants', type=int, default=50, choices=[50, 50, 20], 
                    help='participant clients per round for cifar10, cifar100, tinyimagenet')
parser.add_argument('--device', type=str, default='cuda:2')
parser.add_argument('--device_ids', type=str, default='2')
parser.add_argument('--defense_method', type=str, default='RoCoFed', 
                    choices=['avg', 'bulyan', 'multi_krum', 'trimmed_mean', 
                             'fltrust', 'FedRoLA_LASI', 'FedRoLA_PCSI', 
                             'lasa', 'DP_BREM', 'RoCoFed'])
parser.add_argument('--data_attack_method', type=str, default='Dynamic_LabFlp', 
                    choices=['Static_LabFlp', 'Dynamic_LabFlp', 'Random_Noise'])
parser.add_argument('--model_attack_method', type=str, default='none', 
                    choices=['none', 'mpaf', 'lie', 'Fang', 'min_max', 'min_sum',
                             'AMA', 'Static_opt', 'Dynamic_opt'])
parser.add_argument('--attack_mode', type=str, default='fix_frequency', 
                    choices=['none', 'fix_frequency', 'ratio'])
parser.add_argument('--attack_frequency', type=int, default=1, 
                    help='launch attack every {attack_frequency} rounds')
parser.add_argument('--mal_ratio', type=float, default=0)
parser.add_argument('--attacker_knowledge', type=str, default='agr_updates', 
                    choices=['agr_updates', 'agr_only', 'updates_only', 'agnostic'])

parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--total_rounds', type=int, default=30)
parser.add_argument('--print_eval_step', type=int, default=1)
parser.add_argument('--record_net_step', type=int, default=100)
parser.add_argument('--warmup_rounds', type=float, default=0.5)
parser.add_argument('--lr_decay', type=float, default=0.998)

parser.add_argument('--reuse_synthetic_data', type=bool, default=False)
parser.add_argument('--reuse_global_model', type=bool, default=False)
parser.add_argument('--MIN_SAMPLES_THRESHOLD', type=int, default=32)
parser.add_argument('--stage_num', type=int, default=1)
parser.add_argument('--Ablation_type', type=str, default='none', 
                    choices=['w.AT-SYN', 'unrevise', 'none'])
common_params = parser.parse_args()
