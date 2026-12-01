import time
import random
from xml.parsers.expat import model
import numpy as np
import torch
import copy
import math
import logging
from collections import OrderedDict
from colorama import Fore, Style
from models.builders.global_model import net_initialization
from param_managers.common_params import common_params
from param_managers.bant_params import bant_params
from param_managers.fedlaw_params import fedlaw_params
from param_managers.fltrust_params import fltrust_params
from param_managers.RoCoFed_params import RoCoFed_params
from torch.utils.data import Dataset, DataLoader, sampler
from evaluation.test import test
from colorama import init, Fore, Style
from roles.role_utils import create_statistics_mask, flatten_param, calculate_update, calculate_update_wo_stats, load_global_net
from agr_methods import avg, bulyan, multi_krum, trimmed_mean, fltrust
from agr_methods.FedRoLA import FedRoLA_LASI, FedRoLA_PCSI
from agr_methods.lasa import lasa
from agr_methods.DP_BREM import DP_BREM
from agr_methods.RoCoFed import RoCoFed
from agr_methods.bant import BANT
from agr_methods.fedlaw import FedLAW
random.seed(0)
init()

class Server:

    def __init__(self, clients, train_dataset, test_dataset, pub_dataset, syn_dataset, _time, adversary_list, proxy_dataset):
        net = net_initialization()
        if common_params.stage_num == 2:
            if common_params.defense_method == 'RoCoFed' and common_params.Ablation_type != 'unrevise':
                net = load_global_net(net)
        self.net = net
        self.init_net = copy.deepcopy(net)
        self.clients = clients
        self.participants = None
        self.participant_data_size = 0
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.pub_dataset = pub_dataset
        self.syn_dataset = syn_dataset
        self._time = _time
        self.current_round = 0
        self.total_rounds = common_params.total_rounds
        self.attack_rounds = []
        self.adversary_list = adversary_list
        self.mal_list = []
        self.ben_client_ids = []
        self.mal_client_ids = []
        self.idx_to_cid = dict()
        self.mask_sta = create_statistics_mask(net.state_dict())
        self.exclude_list = []
        self.proxy_dataset = proxy_dataset
        if common_params.defense_method in ['fltrust', 'BANT']:
            self.pub_loader = self.get_train(self.pub_dataset)
        else:
            self.pub_loader = None
        if common_params.defense_method == 'BANT':
            self.bant = BANT(
                momentum_beta=bant_params['momentum_beta'],
                all_zero_beta=bant_params['all_zero_beta'],
            )
        else:
            self.bant = None
        if common_params.defense_method == 'FedLAW':
            self.fedlaw = FedLAW(
                alpha=fedlaw_params['alpha'],
                beta=fedlaw_params['beta'],
                sparsity_start_round=fedlaw_params['sparsity_start_round'],
                sparsity_end_round=fedlaw_params['sparsity_end_round'],
                final_active_ratio=fedlaw_params['final_active_ratio'],
                weight_cap=fedlaw_params['weight_cap'],
                weight_bound_slack=fedlaw_params['weight_bound_slack'],
                malicious_ratio=common_params.mal_ratio,
                gram_diagonal=fedlaw_params['gram_diagonal'],
            )
        else:
            self.fedlaw = None
        self._pending_fedlaw_server_ms = 0.0
        if common_params.defense_method == 'fldetector':
            self.fldetector = FLDetector(nworkers=common_params.n_participants, nbyz=common_params.n_participants * common_params.mal_ratio)
        else:
            self.fldetector = None
        if common_params.defense_method == 'FedRoLA_LASI':
            self.FedRoLA_LASI = FedRoLA_LASI()
        else:
            self.FedRoLA_LASI = None
        if common_params.defense_method == 'FedRoLA_PCSI':
            self.FedRoLA_PCSI = FedRoLA_PCSI()
        else:
            self.FedRoLA_PCSI = None
        if common_params.defense_method == 'DP_BREM':
            self.dp_brem = DP_BREM()
        else:
            self.dp_brem = None
        if common_params.defense_method == 'RoCoFed':
            RoCoFed_config = {**RoCoFed_params, 'sta_mask': self.mask_sta, 'proxy_data': self.proxy_dataset}
            self.RoCoFed = RoCoFed(config=RoCoFed_config)
            self.client_condensed_data_cache = []
        else:
            self.RoCoFed = None
            self.client_condensed_data_cache = None

    def select_participants(self):
        self.current_round += 1
        self.participant_data_size = 0
        if common_params.stage_num == 1:
            attack_method = common_params.data_attack_method
        else:
            attack_method = common_params.model_attack_method
        self.participants = random.sample(list(range(common_params.n_clients)), common_params.n_participants)
        self.participants = sorted(self.participants)
        if not attack_method == 'none':
            if common_params.attack_mode == 'fix_frequency':
                self.attack_rounds = list(range(common_params.attack_frequency, self.total_rounds + 1, common_params.attack_frequency))
        for _id in self.participants:
            self.participant_data_size += self.clients[_id].data_size
        if self.current_round in self.attack_rounds:
            self.ben_client_ids = []
            self.mal_client_ids = []
            for client_id in self.participants:
                if client_id in self.adversary_list:
                    self.mal_client_ids.append(client_id)
                    self.mal_list.append(self.participants.index(client_id))
                else:
                    self.ben_client_ids.append(client_id)
        else:
            self.ben_client_ids = self.participants
            self.mal_client_ids = []
            self.mal_list = []
        if self.current_round in self.attack_rounds and not self.mal_client_ids:
            warning = (
                f'[AttackSkipped] Round {self.current_round} is configured as an '
                'attack round, but no malicious client was selected. Treating it '
                'as a safe round.'
            )
            print(f'{Fore.YELLOW}{warning}{Style.RESET_ALL}')
            logging.warning(warning)
            self.attack_rounds.remove(self.current_round)
        self.idx_to_cid = self.ben_client_ids + self.mal_client_ids
        print(f"{Fore.RED}Adversary List: {self.adversary_list}{Style.RESET_ALL}, {Fore.RED}Malicious Participants' id: {self.mal_client_ids}{Style.RESET_ALL}, {Fore.GREEN}Benign Participants' id: {self.ben_client_ids}{Style.RESET_ALL}, {Fore.RED}Malicious Indexes: {self.mal_list}{Style.RESET_ALL}")

        def format_compact_list(items, items_per_line=10, sort_items=True):
            """"""
            if not items:
                return '[]'
            items_list = list(items)
            if sort_items:
                try:
                    items_list.sort()
                except TypeError:
                    pass
            lines = []
            for i in range(0, len(items_list), items_per_line):
                line_items = [str(item) for item in items_list[i:i + items_per_line]]
                lines.append(', '.join(line_items))
            return '\n  ' + '\n  '.join(lines)
        benign_clients = set(self.participants) - set(self.adversary_list)
        log_message = f"\n{'=' * 50}\n🔴 Adversary List ({len(self.adversary_list)}):\n{format_compact_list(self.adversary_list, sort_items=True)}\n🔴 Malicious Indexes ({len(self.mal_list)}):\n{format_compact_list(self.mal_list, sort_items=True)}\n🟢 Benign Clients ({len(benign_clients)}):\n{format_compact_list(benign_clients, sort_items=True)}\n{'=' * 50}"
        logging.info(log_message)
        if self.current_round in self.attack_rounds:
            attack_msg1 = f'ATTACK Round participants: {self.current_round}: {len(self.participants)}):\n{format_compact_list(self.participants, sort_items=True)}'
            attack_msg2 = f'Participant data size: {self.participant_data_size}'
            print(f'{Fore.RED}{attack_msg1}{Style.RESET_ALL}')
            print(f'{Fore.RED}{attack_msg2}{Style.RESET_ALL}')
            logging.warning(attack_msg1)
            logging.warning(attack_msg2)
        else:
            normal_msg1 = f'SAFE Round participants: {self.current_round}: {len(self.participants)}):\n{format_compact_list(self.participants, sort_items=True)}'
            normal_msg2 = f'Participant data size: {self.participant_data_size}'
            logging.info(normal_msg1)
            logging.info(normal_msg2)

    def aggregate_condensed_data(self):
        net = copy.deepcopy(self.net).to(common_params.device)
        if common_params.Ablation_type == 'unrevise':
            self.RoCoFed.AT_SYN(net, self.client_condensed_data_cache, self.current_round)
        else:
            updated_state_dict = self.RoCoFed.AT_SYN(net, self.client_condensed_data_cache, self.current_round)
            self.net.load_state_dict(updated_state_dict)
        self.idx_to_cid = dict()
        self.mal_list = []

    def aggregate_updates(self, updates, client_data_dict, updates_wo_stats=None,
                          fedlaw_probe_updates=None, fedlaw_probe_losses=None):
        if common_params.defense_method == 'FedLAW':
            self.communication_cost(
                updates, common_params.n_participants,
                method='FedLAW', round_trips=2,
            )
        elif common_params.defense_method == 'BANT':
            self.communication_cost(
                updates, common_params.n_participants, method='BANT'
            )
        else:
            self.communication_cost(updates, common_params.n_participants)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        skip = 0
        if common_params.defense_method == 'avg':
            print('Using simple average aggregation.')
            global_update = avg(updates)
        elif common_params.defense_method == 'bulyan':
            global_update = bulyan(updates, min(math.floor((len(self.participants) - 3) / 4), len(self.adversary_list)))
        elif common_params.defense_method in ['multi_krum', 'krum']:
            multi_k = True if common_params.defense_method == 'multi_krum' else False
            global_update, _ = multi_krum(updates, min(math.floor((len(self.participants) - 3) / 2), len(self.adversary_list)), multi_k)
        elif common_params.defense_method == 'trimmed_mean':
            global_update = trimmed_mean(updates, min(math.floor((len(self.participants) - 1) / 2), len(self.adversary_list)))
        elif common_params.defense_method in ['FedRoLA_LASI', 'FedRoLA_PCSI']:
            selected_client_data_counts = [client_data_dict[client_id] for client_id in self.participants]
            last_rnd_Mg_param = self.net.state_dict()
            clients_params = []
            print(f'Number of updates received: {len(updates)}')
            for i, update in enumerate(updates):
                client_param_dict = OrderedDict()
                start_idx = 0
                for name, param in last_rnd_Mg_param.items():
                    param_size = param.numel()
                    param_shape = param.shape
                    param_update = update[start_idx:start_idx + param_size].reshape(param_shape)
                    start_idx += param_size
                    client_param = param + param_update
                    client_param_dict[name] = client_param
                clients_params.append(client_param_dict)
            print(len(clients_params))
            if common_params.defense_method == 'FedRoLA_LASI':
                FedRoLA_global_params, bad_ids = self.FedRoLA_LASI.detect(last_rnd_Mg_param, clients_params, selected_client_data_counts, self.participants)
            else:
                FedRoLA_global_params, bad_ids = self.FedRoLA_PCSI.detect(last_rnd_Mg_param, clients_params, selected_client_data_counts, self.participants)
        elif common_params.defense_method == 'fltrust':
            net = copy.deepcopy(self.net)
            net.load_state_dict(self.net.state_dict())
            global_update = fltrust(net, self.pub_loader, updates, self.current_round, self.mask_sta)
            global_update = global_update * fltrust_params.alpha
        elif common_params.defense_method == 'BANT':
            trial_batches = list(self.pub_loader)
            server_loss = self._evaluate_loss(self.net, trial_batches)
            client_losses = []
            for update in updates:
                candidate_net = copy.deepcopy(self.net)
                self._apply_flat_update(candidate_net, update)
                client_losses.append(self._evaluate_loss(candidate_net, trial_batches))
            global_update = self.bant.aggregate(
                updates=updates,
                client_ids=self.idx_to_cid,
                server_loss=server_loss,
                client_losses=client_losses,
            )
            logging.info(
                f'[BANT] Round {self.current_round} | Server loss: '
                f'{server_loss:.6f} | Trust scores: '
                f'{self.bant.last_scores.tolist()}'
            )
        elif common_params.defense_method == 'FedLAW':
            if fedlaw_probe_updates is None or fedlaw_probe_losses is None:
                raise ValueError('FedLAW requires its second client-update pass.')
            global_update = self.fedlaw.aggregate(
                updates=updates,
                probe_updates=fedlaw_probe_updates,
                probe_losses=fedlaw_probe_losses,
                client_ids=self.idx_to_cid,
                round_number=self.current_round,
            )
            logging.info(
                f'[FedLAW] Round {self.current_round} | Aggregation weights: '
                f'{self.fedlaw.last_weights.tolist()}'
            )
        elif common_params.defense_method == 'lasa':
            net = copy.deepcopy(self.net)
            net.load_state_dict(self.net.state_dict())
            state_dict_updates = []
            for update_vec in updates:
                state_dict = self.vector_to_net_dict(update_vec.clone(), net.state_dict())
                state_dict_updates.append(state_dict)
            updated_state_dict = lasa(state_dict_updates, net.state_dict())
        elif common_params.defense_method == 'DP_BREM':
            global_update = self.dp_brem.aggregate(updates=updates, client_ids=self.idx_to_cid, current_round=self.current_round)
        elif common_params.defense_method == 'fldetector':
            print('updates: ', len(updates[1]))
            exclude_set = set(self.exclude_list)
            benign_indices = []
            for i, x in enumerate(self.idx_to_cid):
                if x not in exclude_set:
                    benign_indices.append(i)
            updates = updates[benign_indices]
            current_global_weight = flatten_param(self.net.state_dict()).detach().clone().to(common_params.device)
            global_update, self.fldetector.restart_needed, malicious_indices = self.fldetector.aggregate(updates, current_global_weight, self.current_round)
            if self.fldetector.restart_needed:
                self.net = copy.deepcopy(self.init_net)
                self.net.load_state_dict(self.init_net.state_dict())
                print(f'{Fore.RED}  -> [Server] Restarting Global Model as requested by FLDetector...{Style.RESET_ALL}')
                skip = 1
                benign_indices_np = np.array(benign_indices)
                detected_original_indices = benign_indices_np[malicious_indices]
                detected_cids = [self.idx_to_cid[idx] for idx in detected_original_indices]
                self.exclude_list.extend(detected_cids)
                print(f'Malicious Relative Indices: {malicious_indices}')
                print(f'Mapped to Original Indices: {detected_original_indices}')
                print(f'Detected CIDs to Exclude: {detected_cids}')
                print('malicious_indices: ', malicious_indices)
                logging.info(f'Malicious Relative Indices: {malicious_indices}')
                logging.info(f'Mapped to Original Indices: {detected_original_indices}')
                logging.info(f'Detected CIDs to Exclude: {detected_cids}')
                logging.info(f'malicious_indices: {malicious_indices}')
                num_detect_byz = len(malicious_indices)
                self.fldetector = FLDetector(nworkers=common_params.n_participants - num_detect_byz, nbyz=common_params.n_participants * common_params.mal_ratio - num_detect_byz)
        elif common_params.defense_method == 'RoCoFed':
            if common_params.Ablation_type == 'w.AT-SYN':
                global_update = avg(updates)
            else:
                # TE_AGG uses a private work model and only reads this baseline.
                global_update = self.RoCoFed.TE_AGG(updates=updates, global_model=self.net, round=self.current_round)
        else:
            raise ValueError(f'Unknown Defense Method: {common_params.defense_method}')
        if skip:
            skip = 0
            pass
        elif common_params.defense_method in ['FedRoLA_LASI', 'FedRoLA_PCSI']:
            self.net.load_state_dict(FedRoLA_global_params)
        elif common_params.defense_method == 'lasa':
            self.net.load_state_dict(updated_state_dict)
        else:
            start_idx = 0
            net_param = self.net.state_dict()
            for name, param in net_param.items():
                param_ = global_update[start_idx:start_idx + len(param.data.view(-1))].reshape(param.data.shape)
                param_ = param_.to(common_params.device)
                start_idx = start_idx + len(param.data.view(-1))
                net_param[name] = param.data + param_
            self.net.load_state_dict(net_param)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        duration_ms = (
            (end_time - start_time) * 1000 + self._pending_fedlaw_server_ms
        )
        self._pending_fedlaw_server_ms = 0.0
        if not skip:
            logging.info(f'[CompCost] Round {self.current_round} | Method: {common_params.defense_method} | Time: {duration_ms:.4f} ms')
        else:
            logging.info(f'[CompCost] Round {self.current_round} | Method: {common_params.defense_method} | Time: {duration_ms:.4f} ms (Model Restarted)')
        self.idx_to_cid = dict()
        self.mal_list = []

    def communication_cost(self, updates, n_participants, method='Avg',
                           round_trips=1):
        uplink_elements = updates.nelement() * round_trips
        downlink_elements = updates.nelement() / n_participants * round_trips
        element_size = updates.element_size()
        uplink_mb = uplink_elements * element_size / (1024 * 1024)
        downlink_mb = downlink_elements * element_size / (1024 * 1024)
        logging.info(f'[CommCost] Method: {method} | Uplink: {uplink_mb:.4f} MB | Downlink: {downlink_mb:.4f} MB')

    def prepare_fedlaw_probe(self, updates):
        """Build FedLAW's temporary model and account only for server work."""
        if self.fedlaw is None:
            raise RuntimeError('FedLAW is not enabled.')
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        probe_update = self.fedlaw.provisional_update(updates, self.idx_to_cid)
        probe_net = copy.deepcopy(self.net)
        self._apply_flat_update(probe_net, probe_update)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._pending_fedlaw_server_ms = (time.perf_counter() - start_time) * 1000
        return probe_net

    def get_fedlaw_probe_updates(self, probe_net):
        """Run FedLAW's second client pass for benign participants."""
        return self._get_updates_from_model(
            self.ben_client_ids, probe_net, return_losses=True, phase='FedLAW probe'
        )

    def get_fedlaw_mal_updates(self, probe_net):
        """Obtain honest-reference updates for limited-knowledge attackers."""
        return self._get_updates_from_model(
            self.mal_client_ids, probe_net,
            return_losses=False, phase='FedLAW malicious probe',
        )

    def _get_updates_from_model(self, client_ids, base_net, return_losses=False,
                                phase='local train'):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        updates = []
        losses = []
        for client_id in client_ids:
            net = copy.deepcopy(base_net)
            net.load_state_dict(base_net.state_dict())
            trained_net = self.clients[client_id].local_train(net)
            update = calculate_update(trained_net, base_net)
            updates.append(flatten_param(update))
            if return_losses:
                losses.append(
                    self._evaluate_loss(trained_net, self.clients[client_id].data_loader)
                )

        if updates:
            update_tensor = torch.stack(updates).detach()
        else:
            parameter_count = sum(param.numel() for param in base_net.state_dict().values())
            update_tensor = torch.empty(
                (0, parameter_count), device=common_params.device
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        duration_ms = (time.perf_counter() - start_time) * 1000
        logging.info(
            f'[CompCost clients local train] Round {self.current_round} | '
            f'Method: {common_params.defense_method} | Phase: {phase} | '
            f'Time: {duration_ms:.4f} ms'
        )
        if return_losses:
            return update_tensor, losses
        return update_tensor

    @staticmethod
    def _evaluate_loss(model, data_loader):
        criterion = torch.nn.CrossEntropyLoss(reduction='sum')
        was_training = model.training
        model.eval()
        total_loss = 0.0
        total_samples = 0
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(common_params.device)
                labels = labels.to(common_params.device)
                total_loss += criterion(model(inputs), labels).item()
                total_samples += labels.size(0)
        if was_training:
            model.train()
        if total_samples == 0:
            raise ValueError('Cannot evaluate loss on an empty dataset.')
        return total_loss / total_samples

    @staticmethod
    def _apply_flat_update(model, update):
        pointer = 0
        updated_state = OrderedDict()
        for name, parameter in model.state_dict().items():
            parameter_size = parameter.numel()
            delta = update[pointer:pointer + parameter_size].view_as(parameter)
            if parameter.is_floating_point() or parameter.is_complex():
                delta = delta.to(device=parameter.device, dtype=parameter.dtype)
            else:
                delta = delta.round().to(device=parameter.device, dtype=parameter.dtype)
            updated_state[name] = parameter + delta
            pointer += parameter_size
        if pointer != update.numel():
            raise ValueError('Flat update size does not match the model state.')
        model.load_state_dict(updated_state)

    def analyze_update_by_layer(self, global_update):
        param_ptr = 0
        for name, param in self.net.named_parameters():
            param_numel = param.numel()
            layer_update = global_update[param_ptr:param_ptr + param_numel]
            update_norm = torch.norm(layer_update).item()
            if 'bn' in name or 'batch_norm' in name:
                logging.info(f'BatchNorm layer {name} update analysis:')
                logging.info(f'    Mean: {layer_update.mean().item():.8f}')
                logging.info(f'    Std: {layer_update.std().item():.8f}')
                logging.info(f'    Max absolute value: {layer_update.abs().max().item():.8f}')
            param_ptr += param_numel

    def get_benign_updates(self, wo_stats=False):
        if not wo_stats:
            return self._get_updates(self.ben_client_ids)
        else:
            return self._get_updates(self.ben_client_ids, wo_stats=True)

    def get_mal_updates(self, wo_stats=False):
        if not wo_stats:
            return self._get_updates(self.mal_client_ids)
        else:
            return self._get_updates(self.mal_client_ids, wo_stats=False)

    def _get_updates(self, client_ids, wo_stats=False):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        updates = []
        updates_wo_stats = []
        for _id in client_ids:
            net = copy.deepcopy(self.net)
            net.load_state_dict(self.net.state_dict())
            trained_net = self.clients[_id].local_train(net)
            _update = calculate_update(trained_net, self.net)
            param_grad = flatten_param(_update)
            updates = param_grad[None, :] if len(updates) == 0 else torch.cat((updates, param_grad[None, :]), dim=0)
            if wo_stats:
                _update_wo_stats = calculate_update_wo_stats(trained_net, self.net)
                param_grad = _update_wo_stats
                updates_wo_stats = param_grad[None, :] if len(updates_wo_stats) == 0 else torch.cat((updates_wo_stats, param_grad[None, :]), dim=0)
        if len(client_ids) == 0:
            if not wo_stats:
                return torch.tensor([])
            else:
                return (torch.tensor([]), torch.tensor([]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        logging.info(f'[CompCost clients local train] Round {self.current_round} | Method: {common_params.defense_method} | Time: {duration_ms:.4f} ms')
        if not wo_stats:
            return updates.detach()
        else:
            return (updates.detach(), updates_wo_stats.detach())

    def get_train(self, local_data):
        return DataLoader(self.train_dataset, batch_size=common_params.batch_size, sampler=sampler.SubsetRandomSampler(local_data))

    def validate(self, model):
        test_loader = DataLoader(self.test_dataset, batch_size=common_params.batch_size, shuffle=False)
        with torch.no_grad():
            test_l, test_err = test(test_loader, model)
        return (test_l, test_err)

    def vector_to_net_dict(self, vec: torch.Tensor, net_dict) -> None:
        pointer = 0
        for param in net_dict.values():
            num_param = param.numel()
            param.data = vec[pointer:pointer + num_param].view_as(param).data
            pointer += num_param
        return net_dict

class TensorDataset(Dataset):

    def __init__(self, images, labels):
        self.images = images.detach().float()
        self.labels = labels.detach()

    def __getitem__(self, index):
        return (self.images[index], self.labels[index])

    def __len__(self):
        return self.images.shape[0]
