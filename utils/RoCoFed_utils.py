import os
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params
from param_managers.RoCoFed_params import RoCoFed_params
from .utils import ParamDiffAug, DiffAugment
from torchvision import transforms

def load_window_data(map_location=None):
    if common_params.stage_num == 1:
        window_data = (torch.empty(0, device=self.device), torch.empty(0, device=self.device, dtype=torch.long))
        return window_data
    if dataset_related_params.dataset == 'cifar10':
        round = 24
    if dataset_related_params.dataset == 'cifar100':
        round = 19
    if dataset_related_params.dataset == 'tinyimagenet':
        round = 22
    saved_dir = os.path.join('saved_results/', f'{dataset_related_params.dataset}/', f'epoch{RoCoFed_params["train_syn_epochs"]}/', f'{common_params.data_attack_method}/', f'FedIDM/seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    if common_params.Ablation_type == 'unrevise':
        round = 5
        saved_dir = os.path.join('saved_results/', f'{dataset_related_params.dataset}_unrevise/', f'{common_params.data_attack_method}/', f'RoCoFed/seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    data_dir = os.path.join(saved_dir, f'window_data/window_data_round_{round}.pt')
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f': {data_dir}')
    else:
        window_data = torch.load(data_dir, map_location=common_params.device if map_location is None else map_location)
        print(f'trusted_data length: {len(window_data)}')
    return window_data

def S_bar_to_pil_torchvision(S_bar):
    """"""
    to_pil = transforms.ToPILImage()
    pil_images = []
    S_bar = S_bar.cpu()
    for i in range(S_bar.shape[0]):
        img_tensor = S_bar[i]
        img_tensor = torch.clamp(img_tensor, 0, 1)
        pil_img = to_pil(img_tensor)
        pil_images.append(pil_img)
    return pil_images

def process_in_batches(data_tensor, process_func, batch_size):
    """"""
    results = []
    for i in range(0, len(data_tensor), batch_size):
        end_idx = min(i + batch_size, len(data_tensor))
        batch_data = data_tensor[i:end_idx]
        batch_result = process_func(batch_data)
        results.append(batch_result.cpu())
        if i // batch_size % 5 == 0:
            torch.cuda.empty_cache()
    final_result = torch.cat(results, dim=0).to(common_params.device)
    return final_result

def process_large_forward_pass(model, data, targets, criterion, batch_size):
    """"""
    total_loss = 0.0
    model.zero_grad()
    for i in range(0, len(data), batch_size):
        end_idx = min(i + batch_size, len(data))
        batch_data = data[i:end_idx]
        batch_targets = targets[i:end_idx]
        outputs = model(batch_data)
        batch_loss = criterion(outputs, batch_targets)
        scaled_loss = batch_loss * (len(batch_data) / len(data))
        scaled_loss.backward()
        total_loss += batch_loss.item() * len(batch_data)
        if i // batch_size % 5 == 0:
            torch.cuda.empty_cache()
    total_grad_norm = 0.0
    for name, param in model.named_parameters():
        if param.grad is not None:
            total_grad_norm += param.grad.norm().item()
    return total_loss / len(data)

def evaluate_loss_in_batches(model, data, targets, criterion, batch_size):
    """"""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            end_idx = min(i + batch_size, len(data))
            batch_data = data[i:end_idx]
            batch_targets = targets[i:end_idx]
            outputs = model(batch_data)
            batch_loss = criterion(outputs, batch_targets)
            total_loss += batch_loss.item() * len(batch_data)
            if i // batch_size % 5 == 0:
                torch.cuda.empty_cache()
    return total_loss / len(data)

def train_syn_model(net, trusted_condensed_data, current_round):
    """"""
    net.load_state_dict(net.state_dict())
    S_bar, y_bar = trusted_condensed_data
    condensed_dataset = TensorDataset(S_bar, y_bar)
    train_loader = DataLoader(condensed_dataset, batch_size=common_params.batch_size, shuffle=True)
    server_epochs = RoCoFed_params['server_epochs']
    if current_round > RoCoFed_params['lr_decay_round']:
        local_lr = RoCoFed_params['local_lr']
        local_lr_decay = RoCoFed_params['local_lr_decay']
        decay_step = RoCoFed_params['decay_step']
        lr = local_lr * local_lr_decay ** ((current_round - RoCoFed_params['lr_decay_round']) // decay_step)
    else:
        lr = RoCoFed_params['local_lr']
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=RoCoFed_params['momentum'], weight_decay=RoCoFed_params['weight_decay'])
    if dataset_related_params.dataset.lower() == 'cifar10':
        lr_scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    elif dataset_related_params.dataset.lower() == 'tinyimagenet':
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=200, eta_min=0.0001)
    elif dataset_related_params.dataset.lower() == 'cifar100':
        pass
    else:
        raise NotImplementedError(f'RoCoFed_utils: {dataset_related_params.dataset}!')
    criterion = torch.nn.CrossEntropyLoss()
    dsa_strategy = 'color_crop_cutout_flip_scale_rotate'
    dsa_param = ParamDiffAug()
    net.train()
    for epoch in range(server_epochs):
        for inputs, labels in train_loader:
            inputs, labels = (inputs.to(common_params.device), labels.to(common_params.device))
            if RoCoFed_params['dsa']:
                inputs = DiffAugment(inputs, dsa_strategy, param=dsa_param)
            optimizer.zero_grad()
            loss = criterion(net(inputs), labels)
            loss.backward()
            optimizer.step()
        if dataset_related_params.dataset.lower() != 'cifar100':
            lr_scheduler.step()
    return net

def validate_batch(images, labels):
    """"""

def save_model(model, window_data, round):
    saved_dir = os.path.join(f'saved_results/', f'{dataset_related_params.dataset}/', f'{common_params.data_attack_method}/', f'{common_params.defense_method}/', f'seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    os.makedirs(saved_dir, exist_ok=True)
    model_dir = os.path.join(saved_dir, 'global_model')
    data_dir = os.path.join(saved_dir, 'window_data')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    model_save_path = os.path.join(model_dir, f'global_model_round_{round}.pt')
    data_save_path = os.path.join(data_dir, f'window_data_round_{round}.pt')
    torch.save(model.state_dict(), model_save_path)
    torch.save(window_data, data_save_path)

def save_unrevise_data(window_data, round):
    saved_syn_dir = os.path.join(f'saved_results/', f'{dataset_related_params.dataset}_unrevise/', f'{common_params.data_attack_method}/', f'{common_params.defense_method}/', f'seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    data_dir = os.path.join(saved_syn_dir, 'window_data')
    os.makedirs(data_dir, exist_ok=True)
    data_save_path = os.path.join(data_dir, f'window_data_round_{round}.pt')
    torch.save(window_data, data_save_path)

def save_model_and_data(model, window_data, round):
    saved_dir = os.path.join(f'saved_results/', f'{dataset_related_params.dataset}/', f'{common_params.data_attack_method}/', f'{common_params.defense_method}/', f'seed_{dataset_related_params.seed}/', f'drcl_{dataset_related_params.dirichlet_alpha}/', f'round_{round}/')
    os.makedirs(saved_dir, exist_ok=True)
    model_dir = os.path.join(saved_dir, 'global_model')
    data_dir = os.path.join(saved_dir, 'window_data')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    model_save_path = os.path.join(model_dir, f'global_model_round_{round}.pt')
    data_save_path = os.path.join(data_dir, f'window_data_round_{round}.pt')
    torch.save(model.state_dict(), model_save_path)
    torch.save(window_data, data_save_path)

def eva_rectify_performance(y_bar, y_clean, y_bar_polluted):
    """"""
    total = len(y_clean)
    original_correct = [p == c for p, c in zip(y_bar_polluted, y_clean)]
    corrected_correct = [b == c for b, c in zip(y_bar, y_clean)]
    polluted_changed = [p != b for p, b in zip(y_bar_polluted, y_bar)]
    original_wrong = sum((not oc for oc in original_correct))
    original_right = sum(original_correct)
    wrong_changed = sum((not oc and pc for oc, pc in zip(original_correct, polluted_changed)))
    wrong_unchanged = sum((not oc and (not pc) for oc, pc in zip(original_correct, polluted_changed)))
    wrong_to_wrong = sum((not oc and pc and (not cc) for oc, pc, cc in zip(original_correct, polluted_changed, corrected_correct)))
    wrong_to_correct = sum((not oc and pc and cc for oc, pc, cc in zip(original_correct, polluted_changed, corrected_correct)))
    right_to_wrong = sum((oc and pc for oc, pc in zip(original_correct, polluted_changed)))
    original_accuracy = sum(original_correct) / total
    corrected_accuracy = sum(corrected_correct) / total
    accuracy_improvement = corrected_accuracy - original_accuracy
