import copy
import importlib.util
import logging
import os
import random
import site
import sys
import time

from colorama import Back, Fore, Style, init


def _demote_user_site_packages():
    try:
        user_site = site.getusersitepackages()
    except Exception:
        return
    if not user_site:
        return
    normalized_user_site = os.path.normpath(user_site)
    user_paths = [path for path in sys.path if os.path.normpath(path) == normalized_user_site]
    if not user_paths:
        return
    sys.path[:] = [path for path in sys.path if os.path.normpath(path) != normalized_user_site]
    sys.path.extend(user_paths)


def _get_project_root():
    current_file = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(current_file))


def _ensure_project_root_on_path():
    root = _get_project_root()
    if root not in sys.path:
        sys.path.append(root)
    return root


_demote_user_site_packages()

import torch
from torch.utils.data import Subset

project_root = _ensure_project_root_on_path()

from param_managers.common_params import common_params
from attacks.AMA import AMAAdversary
from attacks.Dynamic_opt import Dynamic_optAdversary
from attacks.Fang import FangAdversary
from attacks.fadp import FADPAdversary
from attacks.Random_Noise import RandomNoiseAdversary
from attacks.Static_opt import Static_optAdversary
from attacks.dynamic_LabFlp import DynamicLabFlpAdversary
from attacks.lie import LIEAdversary
from attacks.min_max_sum import MinMaxSumAdversary
from attacks.mpaf import MPAFAdversary
from attacks.static_LabFlp import StaticLabFlpAdversary
from attacks.tamp import TAMPAdversary
from attacks.tamp_proxy_cache import PrivateProxyCache
from data_utils.data_splitting import DataProcessing
from models.builders.global_model import net_initialization
from param_managers.bant_params import bant_params
from param_managers.client_params import client_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params
from param_managers.fedlaw_params import fedlaw_params
from param_managers.fltrust_params import fltrust_params
from roles.client import Client
from roles.run_utils import clean_cuda_memory
from roles.server import Server

init()
log_dir = os.environ.get('ROCOFED_LOG_DIR', '').strip()
if common_params.stage_num == 1:
    attack_method = common_params.data_attack_method
else:
    attack_method = common_params.model_attack_method
if common_params.stage_num == 1:
    log_filename = f'{common_params.data_attack_method}_VS_{common_params.defense_method}.log'
if common_params.stage_num == 2:
    log_filename = f'syn_epochs{RoCoFed_params["train_syn_epochs"]} {common_params.model_attack_method}_VS_{common_params.defense_method}.log'
if log_dir:
    log_dir = os.path.abspath(os.path.expanduser(log_dir))
    os.makedirs(log_dir, exist_ok=True)
    log_filepath = os.path.join(log_dir, log_filename)
    logging.basicConfig(filename=log_filepath, filemode='w', level=logging.INFO, format='%(message)s')
else:
    log_filepath = None
    logging.basicConfig(level=logging.INFO, format='%(message)s')

def log_params_content(file_path):
    """"""
    logging.info(f'{os.path.basename(file_path).upper()} PARAMETERS')
    try:
        module_name = os.path.basename(file_path).replace('.py', '')
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for attr_name in dir(module):
            if not attr_name.startswith('_') and attr_name != 'parser':
                attr_value = getattr(module, attr_name)
                if not callable(attr_value) and (not isinstance(attr_value, type(sys))):
                    if hasattr(attr_value, '__dict__'):
                        logging.info(f'\n{attr_name.upper()}:')
                        logging.info('-' * 40)
                        max_length = max((len(str(key)) for key in vars(attr_value).keys()))
                        for param_name, param_value in vars(attr_value).items():
                            padding = ' ' * (max_length - len(param_name))
                            logging.info(f'  {param_name}:{padding} {param_value}')
                    else:
                        logging.info(f'{attr_name}: {attr_value}')
    except FileNotFoundError:
        logging.error(f'File not found at: {file_path}')
    except Exception as e:
        logging.error(f'Error reading {file_path}: {e}')
    logging.info('')
common_params_path = os.path.join(project_root, 'param_managers', 'common_params.py')
log_params_content(common_params_path)
data_params_path = os.path.join(project_root, 'param_managers', 'data_related_params.py')
log_params_content(data_params_path)
RoCoFed_params_path = os.path.join(project_root, 'param_managers', 'RoCoFed_params.py')
log_params_content(RoCoFed_params_path)
if common_params.defense_method == 'BANT':
    bant_params_path = os.path.join(project_root, 'param_managers', 'bant_params.py')
    log_params_content(bant_params_path)
elif common_params.defense_method == 'FedLAW':
    fedlaw_params_path = os.path.join(project_root, 'param_managers', 'fedlaw_params.py')
    log_params_content(fedlaw_params_path)
logging.info('=' * 80)

class FLRecipe:

    def __init__(self):
        if common_params.stage_num == 1 and attack_method == 'FADP' and common_params.defense_method != 'RoCoFed':
            raise ValueError('FADP Stage 1 requires the RoCoFed defense')
        start_loading_time = time.time()
        print(f'\n--------------------------- L O A D I N G - D A T A ! ---------------------------')
        data_processing = DataProcessing()
        self.local_data_per_client = data_processing.sample_dirichlet_train_data(num_clients=common_params.n_clients)
        if common_params.defense_method == 'fltrust':
            pub_dataset = data_processing.construct_public_dataset(pub_size=fltrust_params.pub_size, iid=fltrust_params.iid)
        elif common_params.defense_method == 'BANT':
            pub_dataset = data_processing.construct_public_dataset(
                pub_size=bant_params['trial_size'], iid=bant_params['iid']
            )
        else:
            pub_dataset = None
        print(f'Time spent: {time.time() - start_loading_time: .4f} seconds!')
        print(f'FL is organized using {Fore.RED}{common_params.defense_method.upper()}{Style.RESET_ALL} on the {Fore.RED}{dataset_related_params.dataset.upper()}{Style.RESET_ALL} dataset ! Current attack method is {Fore.RED}{attack_method.upper()}{Style.RESET_ALL} !')
        print(f'----------------------------------- L O A D E D ! -----------------------------------\n')
        empty_clients = []
        for client_id, data in self.local_data_per_client.items():
            if len(data) == 0:
                empty_clients.append(client_id)
        self.start_time = time.localtime(time.time())
        clients = []
        local_data_keys = list(self.local_data_per_client.keys())
        local_dists_keys = list(data_processing.local_dists.keys())
        for client_id in local_data_keys:
            if client_id in data_processing.local_dists:
                local_data = self.local_data_per_client[client_id]
                local_dist = data_processing.local_dists[client_id]
                client = Client(_id=client_id, local_data=local_data, local_dist=local_dist, _time=self.start_time)
                clients.append(client)
        if attack_method == 'none':
            self.n_attackers = 0
            self.adversary_list = []
        else:
            self.n_attackers = int(common_params.n_clients * common_params.mal_ratio)
            print('n_attackers: ', self.n_attackers)
            print('clients_num: ', len(clients))
            seed = len(clients)
            random.seed(seed)
            self.adversary_list = sorted(random.sample(list(range(len(clients))), self.n_attackers))
            if attack_method == 'mpaf':
                base_net = net_initialization()
                seed = len(clients)
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                random_param = dict()
                for name, param in base_net.state_dict().items():
                    random_param[name] = torch.normal(0, 0.05, param.size())
                base_net.load_state_dict(random_param)
                self.adversary = MPAFAdversary(self.adversary_list, base_net)
            elif attack_method == 'lie':
                if common_params.attacker_knowledge not in ['updates_only', 'agr_updates']:
                    raise ValueError("LIE attack only supports 'updates_only' or 'agr_updates' knowledge!")
                self.adversary = LIEAdversary(self.adversary_list)
            elif attack_method == 'Fang':
                if common_params.attacker_knowledge not in ['agr_only', 'agr_updates']:
                    raise ValueError("Fang attack only supports 'agr_only' or 'agr_updates' knowledge!")
                self.adversary = FangAdversary(self.adversary_list)
            elif attack_method in ['min_max', 'min_sum']:
                self.adversary = MinMaxSumAdversary(self.adversary_list)
            elif attack_method == 'tamp':
                self.adversary = TAMPAdversary(self.adversary_list, common_params)
                self.tamp_proxies = {}
                if common_params.tamp_proxy_dir and not os.path.isdir(common_params.tamp_proxy_dir):
                    raise FileNotFoundError(f'TAMP private proxy directory: {common_params.tamp_proxy_dir}')
            elif attack_method == 'AMA':
                self.adversary = AMAAdversary(self.adversary_list)
            elif attack_method == 'Random_Noise':
                self.adversary = RandomNoiseAdversary(self.adversary_list)
            elif attack_method == 'Static_LabFlp':
                self.adversary = StaticLabFlpAdversary(self.adversary_list)
            elif attack_method == 'FADP':
                self.adversary = FADPAdversary(self.adversary_list)
            elif attack_method == 'Dynamic_LabFlp':
                self.adversary = DynamicLabFlpAdversary(self.adversary_list)
            elif attack_method == 'Static_opt':
                self.adversary = Static_optAdversary(self.adversary_list)
            elif attack_method == 'Dynamic_opt':
                self.adversary = Dynamic_optAdversary(self.adversary_list)
            else:
                raise ValueError('Unknown Attack Method !')
        self.server = Server(clients, data_processing.train_dataset, data_processing.test_dataset, pub_dataset, data_processing.syn_dataset, self.start_time, self.adversary_list, data_processing.proxy_dataset)
        for client in clients:
            client.server = self.server
            client.data_loader = self.server.get_train(client.local_data)
            if common_params.defense_method == 'RoCoFed' and common_params.stage_num == 1:
                client.prepare_synthesis()
        self.results = {'test_l': [], 'test_err': []}

    def fl_train(self):
        _time = self.start_time
        _path = f'{attack_method}_{_time[0]}-{_time[1]:02}-{_time[2]:02}_{_time[3]:02}-{_time[4]:02}-{_time[5]:02}'
        saved_result_path = f'results/{dataset_related_params.dataset}/{common_params.defense_method}'
        if not os.path.exists(saved_result_path):
            os.makedirs(saved_result_path)
        res_path = os.path.join(saved_result_path, f'{_path}.pt')
        args_path = os.path.join(saved_result_path, f'{_path}.txt')
        hyper_params = client_params
        for k, v in vars(common_params).items():
            hyper_params[k] = v
        for k, v in vars(dataset_related_params).items():
            hyper_params[k] = v
        for k, v in vars(fltrust_params).items():
            hyper_params[k] = v
        if common_params.defense_method == 'BANT':
            hyper_params.update({f'bant_{k}': v for k, v in bant_params.items()})
        elif common_params.defense_method == 'FedLAW':
            hyper_params.update({f'fedlaw_{k}': v for k, v in fedlaw_params.items()})
        with open(args_path, 'w') as f:
            for eachArg, value in hyper_params.items():
                f.writelines(eachArg + ': ' + str(value) + '\n')
        for current_round in range(1, common_params.total_rounds + 1):
            start_time = time.time()
            self.server.select_participants()
            if common_params.stage_num == 1:
                self.server.client_condensed_data_cache = []
                if attack_method == 'FADP' and current_round in self.server.attack_rounds:
                    # The round-start global model is the client's broadcast proxy.
                    self.adversary.begin_round(self.server.net, current_round)
                    if current_round <= self.server.RoCoFed.syn_delta:
                        logging.info('FADP round=%s: proxy precedes first global synthetic training', current_round)
                if attack_method == 'Dynamic_LabFlp':
                    if self.adversary.crafted_model is None:
                        self.adversary.crafted_model = copy.deepcopy(self.server.net).to(common_params.device)
                    crafted_model = copy.deepcopy(self.adversary.crafted_model).to(common_params.device)
                    for adv_id in self.adversary.adversary_list:
                        crafted_model = self.server.clients[adv_id].local_train(crafted_model)
                        crafted_model = crafted_model.to(common_params.device)
                    self.adversary.crafted_model = crafted_model.to(common_params.device)
                if current_round not in self.server.attack_rounds:
                    print(f'{Fore.GREEN}Safe Round ! No Attack Launched !{Style.RESET_ALL}')
                    for i, _id in enumerate(self.server.participants):
                        S, y = self.server.clients[_id].local_data_synthesis()
                        self.server.client_condensed_data_cache.append((S, y, y))
                    total_samples = sum((len(y) for S, y, clean_y in self.server.client_condensed_data_cache))
                    pass
                else:
                    for i, _id in enumerate(self.server.participants):
                        if _id not in self.server.adversary_list:
                            img, lab = self.server.clients[_id].local_data_synthesis()
                            self.server.client_condensed_data_cache.append((img.to(common_params.device), lab.to(common_params.device), lab.to(common_params.device)))
                        else:
                            if attack_method == 'Random_Noise':
                                if i == 0:
                                    print(f'---> \x1b[31mRandom Noise Attack\x1b[0m during warming up phase. <---')
                                imgs = []
                                poisoned_labs = []
                                clean_labs = []
                                if len(self.server.clients[_id].trainable_classes):
                                    for cls in self.server.clients[_id].trainable_classes:
                                        syn_img_on_cls, syn_lab_on_cls = self.adversary.generate_imgs_on_cls(cls)
                                        syn_img_on_cls = syn_img_on_cls.to(common_params.device)
                                        syn_lab_on_cls = syn_lab_on_cls.to(common_params.device)
                                        imgs.append(syn_img_on_cls)
                                        poisoned_labs.append(syn_lab_on_cls)
                                        clean_labs.append(cls * torch.ones_like(syn_lab_on_cls))
                                    if len(imgs):
                                        img = torch.cat(imgs, dim=0)
                                        poisoned_lab = torch.cat(poisoned_labs, dim=0)
                                        clean_lab = torch.cat(clean_labs, dim=0)
                                    else:
                                        img = torch.Tensor().to(common_params.device)
                                        poisoned_lab = torch.Tensor().to(common_params.device).long()
                                        clean_lab = torch.Tensor().to(common_params.device).long()
                                else:
                                    img = torch.Tensor().to(common_params.device)
                                    poisoned_lab = torch.Tensor().to(common_params.device).long()
                                    clean_lab = torch.Tensor().to(common_params.device).long()
                            else:
                                img, clean_lab = self.server.clients[_id].local_data_synthesis()
                                if len(clean_lab) == 0:
                                    self.server.client_condensed_data_cache.append((img, clean_lab, clean_lab))
                                    continue
                                poisoned_lab = copy.deepcopy(clean_lab)
                                if attack_method == 'Static_LabFlp':
                                    img, poisoned_lab = self.adversary.mod_data(img, poisoned_lab, num_of_adv_imgs=len(clean_lab))
                                if attack_method == 'Dynamic_LabFlp':
                                    img, poisoned_lab = self.adversary.mod_data(img, poisoned_lab, num_of_adv_imgs=len(clean_lab))
                                if attack_method == 'FADP':
                                    client = self.server.clients[_id]
                                    img, poisoned_lab = self.adversary.mod_data(
                                        img, clean_lab, client.images_all,
                                        client.indices_class, _id)
                            self.server.client_condensed_data_cache.append((img.to(common_params.device), poisoned_lab.to(common_params.device), clean_lab.to(common_params.device)))
                        clean_cuda_memory()
                    total_samples = sum((len(clean_y) for S, y, clean_y in self.server.client_condensed_data_cache))
                    logging.info(f'Total number of synthesized samples: {total_samples}')
                    pass
                if attack_method == 'FADP':
                    self.adversary.end_round()
                self.server.aggregate_condensed_data()
            else:
                client_data_dict = {client_id: len(data) for client_id, data in self.local_data_per_client.items()}
                if common_params.defense_method in ['fltrust', 'RoCoFed']:
                    updates, updates_wo_stats = self.server.get_benign_updates(wo_stats=True)
                else:
                    updates = self.server.get_benign_updates()
                    updates_wo_stats = None
                if current_round in self.server.attack_rounds:
                    if attack_method == 'tamp':
                        updates = self._append_tamp_updates(updates, self.server.net)
                        if updates_wo_stats is not None:
                            updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    elif attack_method == 'mpaf':
                        if common_params.defense_method == 'fldetector':
                            print(f'{Fore.RED}Launching Attacks !{Style.RESET_ALL}')
                            updates, updates_wo_stats = self.adversary.modify_updates(updates, self.server.net, self.server.mal_list, updates_wo_stats, True)
                        elif common_params.defense_method == 'fltrust':
                            updates, updates_wo_stats = self.adversary.modify_updates(updates, self.server.net, self.server.mal_list, updates_wo_stats, True)
                        else:
                            updates = self.adversary.modify_updates(updates, self.server.net, self.server.mal_list)
                    elif attack_method == 'lie':
                        updates = self.adversary.modify_updates(updates, len(self.server.mal_list))
                        updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    elif attack_method == 'Fang':
                        model_re_dict = self.server.net.state_dict()
                        model_re = torch.cat([param.flatten() for _, param in sorted(model_re_dict.items(), key=lambda x: x[0])], dim=0)
                        if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
                            agg_grads = torch.mean(updates, dim=0)
                            deviation = torch.sign(agg_grads)
                            updates = self.adversary.modify_updates(updates, model_re, deviation, len(self.server.mal_list))
                        else:
                            mal_updates = self.server.get_mal_updates()
                            agg_grads = torch.mean(mal_updates, dim=0)
                            deviation = torch.sign(agg_grads)
                            mal_updates = self.adversary.modify_updates(mal_updates, model_re, deviation, len(self.server.mal_list))
                            updates = torch.cat([updates, mal_updates], dim=0)
                        updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    elif attack_method in ['min_max', 'min_sum']:
                        if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
                            updates = self.adversary.modify_updates(updates, len(self.server.mal_list))
                        else:
                            mal_updates = self.server.get_mal_updates()
                            updates = self.adversary.modify_updates(updates, len(self.server.mal_list), mal_updates)
                        updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    elif attack_method == 'Static_opt':
                        updates = self.adversary.modify_updates(updates, len(self.server.mal_list))
                        updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    elif attack_method == 'AMA':
                        last_rnd_Mg_net = copy.deepcopy(self.server.net)
                        mal_features = []
                        mal_labels = []
                        for mal_client_id in self.server.mal_client_ids:
                            if mal_client_id in self.local_data_per_client:
                                client_indices = self.local_data_per_client[mal_client_id]
                                for idx in client_indices:
                                    feature, label = self.server.train_dataset[idx]
                                    mal_features.append(feature.unsqueeze(0))
                                    mal_labels.append(torch.tensor([label]))
                            else:
                                raise ValueError('Malicious client {mal_client_id} not found in local_data_per_client!')
                        if mal_features and mal_labels:
                            mal_merge_features = torch.cat(mal_features, dim=0)
                            mal_merge_labels = torch.cat(mal_labels, dim=0)
                            mal_merge_data = (mal_merge_features, mal_merge_labels)
                        else:
                            mal_merge_data = None
                        updates = self.adversary.modify_updates(updates, last_rnd_Mg_net, mal_merge_data, len(self.server.mal_list), self.server.current_round)
                        updates_wo_stats = updates[:, self.server.mask_sta.bool()]
                    else:
                        raise ValueError('Unknown Attack Method !')
                    torch.set_printoptions(threshold=torch.inf)
                    torch.set_printoptions(profile='default')
                fedlaw_probe_updates = None
                fedlaw_probe_losses = None
                if common_params.defense_method == 'FedLAW':
                    fedlaw_probe_updates, fedlaw_probe_losses = self._collect_fedlaw_probe(updates)
                if common_params.defense_method in ['fltrust', 'fldetector', 'RoCoFed']:
                    self.server.aggregate_updates(updates, client_data_dict, updates_wo_stats=updates_wo_stats)
                elif common_params.defense_method == 'FedLAW':
                    self.server.aggregate_updates(
                        updates,
                        client_data_dict,
                        fedlaw_probe_updates=fedlaw_probe_updates,
                        fedlaw_probe_losses=fedlaw_probe_losses,
                    )
                else:
                    self.server.aggregate_updates(updates, client_data_dict)
            test_l, test_err = self.server.validate(self.server.net)
            self.results['test_l'].append(test_l)
            self.results['test_err'].append(test_err)
            if self.server.current_round % common_params.print_eval_step == 0:
                print(f'{Back.BLACK}[Round: {self.server.current_round: 04}], Test Error: {test_err: .4f}, Test Loss: {test_l: .4f}, Time spent: {time.time() - start_time: .4f} seconds, Time needed: {(time.time() - start_time) * (common_params.total_rounds - self.server.current_round) / 3600: .4f}hours.{Style.RESET_ALL}\n')
                logging.info(f'[Round: {self.server.current_round:04}]')
                logging.info(f'  Test Error:     {test_err:.4f}')
                logging.info(f'  Test Loss:      {test_l:.4f}')
                logging.info(f'  Time Spent:     {time.time() - start_time:.2f} seconds')
                logging.info(f'  Time Needed:    {(time.time() - start_time) * (common_params.total_rounds - self.server.current_round) / 3600:.2f} hours')
                logging.info('')

    def _prepare_tamp_proxy(self, client, device):
        if client._id not in self.tamp_proxies:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            if not hasattr(self, '_tamp_proxy_cache'):
                self._tamp_proxy_cache = PrivateProxyCache(
                    common_params.tamp_proxy_dir,
                    checkpoint=getattr(self.server.net, '_tamp_stage1_checkpoint', None),
                    dataset=dataset_related_params.dataset, seed=dataset_related_params.seed,
                    n_clients=common_params.n_clients, ipc=RoCoFed_params['img_per_class'],
                )
            proxy = self._tamp_proxy_cache.load(client)
            source = 'stage1_cache'
            if proxy is None:
                seed = dataset_related_params.seed + client._id
                proxy = client.synthesize_private_proxy(seed)
                source = 'local_condensation'
            self.tamp_proxies[client._id] = proxy
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            logging.info('TAMP client=%s proxy_source=%s samples=%s proxy_prepare_ms=%.3f',
                         client._id, source, len(proxy[1]), (time.perf_counter() - start) * 1000)
        return self.tamp_proxies[client._id]

    def _append_tamp_updates(self, updates, base_model):
        device = next(base_model.parameters()).device
        round_number = self.server.current_round
        clients = [self.server.clients[client_id] for client_id in self.server.mal_client_ids]
        if not clients:
            return updates
        proxies = {}
        if self.adversary.steps:
            for client in clients:
                images, labels = self._prepare_tamp_proxy(client, device)
                if len(labels):
                    proxies[client._id] = (images, labels)

        shared_proxy = None
        proxy_bytes = {}
        shared_bytes = 0
        if common_params.tamp_share_proxy and proxies:
            start = time.perf_counter()
            images, labels = zip(*proxies.values())
            shared_proxy = (torch.cat(images), torch.cat(labels))
            proxy_bytes = {client_id: sum(tensor.numel() * tensor.element_size() for tensor in pair)
                           for client_id, pair in proxies.items()}
            shared_bytes = sum(proxy_bytes.values())
            logging.info('TAMP round=%s shared_proxy_clients=%s samples=%s classes=%s/%s pooling_ms=%.3f',
                         round_number, len(proxies), len(shared_proxy[1]),
                         len(shared_proxy[1].unique()), dataset_related_params.num_classes,
                         (time.perf_counter() - start) * 1000)

        mal_updates = []
        for client in clients:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            clean_model = client.local_train(copy.deepcopy(base_model))
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            logging.info('TAMP round=%s client=%s local_train_ms=%.3f', round_number,
                         client._id, (time.perf_counter() - start) * 1000)
            proxy = proxies.get(client._id)
            if shared_proxy is not None:
                logging.info('TAMP round=%s client=%s simulated_peer_proxy_bytes=%s',
                             round_number, client._id, shared_bytes - proxy_bytes.get(client._id, 0))
                proxy = shared_proxy
            local_data = Subset(self.server.syn_dataset, client.local_data)
            seed = dataset_related_params.seed + round_number * common_params.n_clients + client._id
            mal_updates.append(self.adversary.poison(
                base_model, clean_model, local_data, proxy,
                local_lr=client.local_learning_rate(), seed=seed, client_id=client._id,
                round_number=round_number, num_classes=dataset_related_params.num_classes,
            ))
            del clean_model
        mal_updates = torch.stack(mal_updates)
        return torch.cat((updates, mal_updates)) if updates.numel() else mal_updates

    def _collect_fedlaw_probe(self, updates):
        """Execute Algorithm 2's second communication/client-update pass."""
        probe_net = self.server.prepare_fedlaw_probe(updates)
        probe_updates, probe_losses = self.server.get_fedlaw_probe_updates(probe_net)
        if self.server.current_round in self.server.attack_rounds:
            probe_updates = self._apply_fedlaw_probe_attack(probe_updates, probe_net)

        malicious_count = len(probe_updates) - len(probe_losses)
        if malicious_count < 0:
            raise ValueError('FedLAW probe returned fewer updates than losses.')
        if malicious_count:
            # Existing model-poisoning attacks in this project alter updates but
            # do not define forged scalar losses.  A neutral benign mean keeps
            # the attack model unchanged while providing Algorithm 2's f-tilde.
            neutral_loss = sum(probe_losses) / len(probe_losses) if probe_losses else 0.0
            probe_losses.extend([neutral_loss] * malicious_count)

        expected_count = len(self.server.idx_to_cid)
        if len(updates) != expected_count or len(probe_updates) != expected_count:
            raise ValueError(
                'FedLAW requires one original and one probe update per participant.'
            )
        del probe_net
        return probe_updates.detach(), probe_losses

    def _apply_fedlaw_probe_attack(self, updates, probe_net):
        """Apply the configured model attack to FedLAW's probe responses."""
        malicious_count = len(self.server.mal_list)
        if attack_method == 'tamp':
            return self._append_tamp_updates(updates, probe_net)
        if attack_method == 'mpaf':
            return self.adversary.modify_updates(
                updates, probe_net, self.server.mal_list
            )
        if attack_method == 'lie':
            return self.adversary.modify_updates(updates, malicious_count)
        if attack_method == 'Fang':
            model_re_dict = probe_net.state_dict()
            model_re = torch.cat([
                param.flatten()
                for _, param in sorted(model_re_dict.items(), key=lambda x: x[0])
            ], dim=0)
            if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
                deviation = torch.sign(torch.mean(updates, dim=0))
                return self.adversary.modify_updates(
                    updates, model_re, deviation, malicious_count
                )
            mal_updates = self.server.get_fedlaw_mal_updates(probe_net)
            deviation = torch.sign(torch.mean(mal_updates, dim=0))
            mal_updates = self.adversary.modify_updates(
                mal_updates, model_re, deviation, malicious_count
            )
            return torch.cat([updates, mal_updates], dim=0)
        if attack_method in ['min_max', 'min_sum']:
            if common_params.attacker_knowledge in ['agr_updates', 'updates_only']:
                return self.adversary.modify_updates(updates, malicious_count)
            mal_updates = self.server.get_fedlaw_mal_updates(probe_net)
            return self.adversary.modify_updates(
                updates, malicious_count, mal_updates
            )
        if attack_method == 'Static_opt':
            return self.adversary.modify_updates(updates, malicious_count)
        if attack_method == 'AMA':
            mal_features = []
            mal_labels = []
            for malicious_client_id in self.server.mal_client_ids:
                if malicious_client_id not in self.local_data_per_client:
                    raise ValueError(
                        f'Malicious client {malicious_client_id} not found in local_data_per_client!'
                    )
                for idx in self.local_data_per_client[malicious_client_id]:
                    feature, label = self.server.train_dataset[idx]
                    mal_features.append(feature.unsqueeze(0))
                    mal_labels.append(torch.tensor([label]))
            mal_merge_data = None
            if mal_features and mal_labels:
                mal_merge_data = (
                    torch.cat(mal_features, dim=0),
                    torch.cat(mal_labels, dim=0),
                )
            return self.adversary.modify_updates(
                updates,
                copy.deepcopy(probe_net),
                mal_merge_data,
                malicious_count,
                self.server.current_round,
            )
        raise ValueError('Unknown Attack Method !')

if __name__ == '__main__':
    fl_recipe = FLRecipe()
    fl_recipe.fl_train()
