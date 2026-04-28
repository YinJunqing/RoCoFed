from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage.interpolation import rotate as scipyrotate
from torchvision import transforms

def get_default_convnet_setting():
    net_width, net_depth, net_act, net_norm, net_pooling = (128, 3, 'relu', 'instancenorm', 'avgpooling')
    return (net_width, net_depth, net_act, net_norm, net_pooling)

def distance_wb(gwr, gws):
    shape = gwr.shape
    if len(shape) == 4:
        gwr = gwr.reshape(shape[0], shape[1] * shape[2] * shape[3])
        gws = gws.reshape(shape[0], shape[1] * shape[2] * shape[3])
    elif len(shape) == 3:
        gwr = gwr.reshape(shape[0], shape[1] * shape[2])
        gws = gws.reshape(shape[0], shape[1] * shape[2])
    elif len(shape) == 2:
        tmp = 'do nothing'
    elif len(shape) == 1:
        gwr = gwr.reshape(1, shape[0])
        gws = gws.reshape(1, shape[0])
        return torch.tensor(0, dtype=torch.float, device=gwr.device)
    dis_weight = torch.sum(1 - torch.sum(gwr * gws, dim=-1) / (torch.norm(gwr, dim=-1) * torch.norm(gws, dim=-1) + 1e-06))
    dis = dis_weight
    return dis

def match_loss(gw_syn, gw_real, device, dis_metric):
    dis = torch.tensor(0.0).to(device)
    if dis_metric == 'ours':
        for ig in range(len(gw_real)):
            gwr = gw_real[ig]
            gws = gw_syn[ig]
            dis += distance_wb(gwr, gws)
    elif dis_metric == 'mse':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape(-1))
            gw_syn_vec.append(gw_syn[ig].reshape(-1))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = torch.sum((gw_syn_vec - gw_real_vec) ** 2)
    elif dis_metric == 'cos':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape(-1))
            gw_syn_vec.append(gw_syn[ig].reshape(-1))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = 1 - torch.sum(gw_real_vec * gw_syn_vec, dim=-1) / (torch.norm(gw_real_vec, dim=-1) * torch.norm(gw_syn_vec, dim=-1) + 1e-06)
    else:
        exit('unknown distance function: %s' % dis_metric)
    return dis

def get_loops(ipc):
    if ipc == 1:
        outer_loop, inner_loop = (1, 1)
    elif ipc == 10:
        outer_loop, inner_loop = (10, 50)
    elif ipc == 20:
        outer_loop, inner_loop = (20, 25)
    elif ipc == 30:
        outer_loop, inner_loop = (30, 20)
    elif ipc == 40:
        outer_loop, inner_loop = (40, 15)
    elif ipc == 50:
        outer_loop, inner_loop = (50, 10)
    else:
        outer_loop, inner_loop = (0, 0)
        exit('loop hyper-parameters are not defined for %d ipc' % ipc)
    return (outer_loop, inner_loop)

def augment(images, dc_aug_param, device):
    if dc_aug_param is not None and dc_aug_param['strategy'] != 'none':
        scale = dc_aug_param['scale']
        crop = dc_aug_param['crop']
        rotate = dc_aug_param['rotate']
        noise = dc_aug_param['noise']
        strategy = dc_aug_param['strategy']
        shape = images.shape
        mean = []
        for c in range(shape[1]):
            mean.append(float(torch.mean(images[:, c])))

        def cropfun(i):
            im_ = torch.zeros(shape[1], shape[2] + crop * 2, shape[3] + crop * 2, dtype=torch.float, device=device)
            for c in range(shape[1]):
                im_[c] = mean[c]
            im_[:, crop:crop + shape[2], crop:crop + shape[3]] = images[i]
            r, c = (np.random.permutation(crop * 2)[0], np.random.permutation(crop * 2)[0])
            images[i] = im_[:, r:r + shape[2], c:c + shape[3]]

        def scalefun(i):
            h = int(np.random.uniform(1 - scale, 1 + scale) * shape[2])
            w = int(np.random.uniform(1 - scale, 1 + scale) * shape[2])
            tmp = F.interpolate(images[i:i + 1], [h, w])[0]
            mhw = max(h, w, shape[2], shape[3])
            im_ = torch.zeros(shape[1], mhw, mhw, dtype=torch.float, device=device)
            r = int((mhw - h) / 2)
            c = int((mhw - w) / 2)
            im_[:, r:r + h, c:c + w] = tmp
            r = int((mhw - shape[2]) / 2)
            c = int((mhw - shape[3]) / 2)
            images[i] = im_[:, r:r + shape[2], c:c + shape[3]]

        def rotatefun(i):
            im_ = scipyrotate(images[i].cpu().data.numpy(), angle=np.random.randint(-rotate, rotate), axes=(-2, -1), cval=np.mean(mean))
            r = int((im_.shape[-2] - shape[-2]) / 2)
            c = int((im_.shape[-1] - shape[-1]) / 2)
            images[i] = torch.tensor(im_[:, r:r + shape[-2], c:c + shape[-1]], dtype=torch.float, device=device)

        def noisefun(i):
            images[i] = images[i] + noise * torch.randn(shape[1:], dtype=torch.float, device=device)
        augs = strategy.split('_')
        for i in range(shape[0]):
            choice = np.random.permutation(augs)[0]
            if choice == 'crop':
                cropfun(i)
            elif choice == 'scale':
                scalefun(i)
            elif choice == 'rotate':
                rotatefun(i)
            elif choice == 'noise':
                noisefun(i)
    return images

def get_daparam1(dataset):
    dc_aug_param = dict()
    dc_aug_param['crop'] = 4
    dc_aug_param['scale'] = 0.2
    dc_aug_param['rotate'] = 45
    dc_aug_param['noise'] = 0.001
    dc_aug_param['strategy'] = 'crop_scale_rotate_noise'
    if dataset == 'MNIST':
        dc_aug_param['strategy'] = 'crop_scale_rotate'
    return dc_aug_param

def get_daparam2(dataset):
    dc_aug_param = dict()
    dc_aug_param['crop'] = 3
    dc_aug_param['scale'] = 0.3
    dc_aug_param['rotate'] = 40
    dc_aug_param['noise'] = 0.005
    dc_aug_param['strategy'] = 'crop_scale_rotate_noise'
    return dc_aug_param

class ParamDiffAug:

    def __init__(self, aug_mode='S', prob_flip=0.5, ratio_scale=1.2, ratio_rotate=15.0, ratio_crop_pad=0.125, ratio_cutout=0.5, brightness=1.0, saturation=2.0, contrast=0.5):
        self.aug_mode = aug_mode
        self.prob_flip = prob_flip
        self.ratio_scale = ratio_scale
        self.ratio_rotate = ratio_rotate
        self.ratio_crop_pad = ratio_crop_pad
        self.ratio_cutout = ratio_cutout
        self.brightness = brightness
        self.saturation = saturation
        self.contrast = contrast

def set_seed_DiffAug(param):
    if param.latestseed == -1:
        return
    else:
        torch.random.manual_seed(param.latestseed)
        param.latestseed += 1

def DiffAugment(x, strategy='', seed=-1, param=None):
    if strategy == 'None' or strategy == 'none' or strategy == '':
        return x
    if seed == -1:
        param.Siamese = False
    else:
        param.Siamese = True
    param.latestseed = seed
    if strategy:
        if param.aug_mode == 'M':
            for p in strategy.split('_'):
                for f in AUGMENT_FNS[p]:
                    x = f(x, param)
        elif param.aug_mode == 'S':
            pbties = strategy.split('_')
            set_seed_DiffAug(param)
            p = pbties[torch.randint(0, len(pbties), size=(1,)).item()]
            for f in AUGMENT_FNS[p]:
                x = f(x, param)
        else:
            exit('unknown augmentation mode: %s' % param.aug_mode)
        x = x.contiguous()
    return x

def rand_scale(x, param):
    ratio = param.ratio_scale
    set_seed_DiffAug(param)
    sx = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    set_seed_DiffAug(param)
    sy = torch.rand(x.shape[0]) * (ratio - 1.0 / ratio) + 1.0 / ratio
    theta = [[[sx[i], 0, 0], [0, sy[i], 0]] for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.Siamese:
        theta[:] = theta.clone()[0]
    grid = F.affine_grid(theta, x.shape, align_corners=False).to(x.device)
    x = F.grid_sample(x, grid, align_corners=False)
    return x

def rand_rotate(x, param):
    ratio = param.ratio_rotate
    set_seed_DiffAug(param)
    theta = (torch.rand(x.shape[0]) - 0.5) * 2 * ratio / 180 * float(np.pi)
    theta = [[[torch.cos(theta[i]), torch.sin(-theta[i]), 0], [torch.sin(theta[i]), torch.cos(theta[i]), 0]] for i in range(x.shape[0])]
    theta = torch.tensor(theta, dtype=torch.float)
    if param.Siamese:
        theta[:] = theta.clone()[0]
    grid = F.affine_grid(theta, x.shape, align_corners=False).to(x.device)
    x = F.grid_sample(x, grid, align_corners=False)
    return x

def rand_flip(x, param):
    prob = param.prob_flip
    set_seed_DiffAug(param)
    randf = torch.rand(x.size(0), 1, 1, 1, device=x.device)
    if param.Siamese:
        randf[:] = randf.clone()[0]
    return torch.where(randf < prob, x.flip(3), x)

def rand_brightness(x, param):
    ratio = param.brightness
    set_seed_DiffAug(param)
    randb = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        randb[:] = randb.clone()[0]
    x = x + (randb - 0.5) * ratio
    return x

def rand_saturation(x, param):
    ratio = param.saturation
    x_mean = x.mean(dim=1, keepdim=True)
    set_seed_DiffAug(param)
    rands = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        rands[:] = rands.clone()[0]
    x = (x - x_mean) * (rands * ratio) + x_mean
    return x

def rand_contrast(x, param):
    ratio = param.contrast
    x_mean = x.mean(dim=[1, 2, 3], keepdim=True)
    set_seed_DiffAug(param)
    randc = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if param.Siamese:
        randc[:] = randc.clone()[0]
    x = (x - x_mean) * (randc + ratio) + x_mean
    return x

def rand_crop(x, param):
    ratio = param.ratio_crop_pad
    shift_x, shift_y = (int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5))
    set_seed_DiffAug(param)
    translation_x = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    set_seed_DiffAug(param)
    translation_y = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    if param.Siamese:
        translation_x[:] = translation_x.clone()[0]
        translation_y[:] = translation_y.clone()[0]
    grid_batch, grid_x, grid_y = torch.meshgrid(torch.arange(x.size(0), dtype=torch.long, device=x.device), torch.arange(x.size(2), dtype=torch.long, device=x.device), torch.arange(x.size(3), dtype=torch.long, device=x.device), indexing='ij')
    grid_x = torch.clamp(grid_x + translation_x + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + translation_y + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    x = x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)
    return x

def rand_cutout(x, param):
    ratio = param.ratio_cutout
    cutout_size = (int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5))
    set_seed_DiffAug(param)
    offset_x = torch.randint(0, x.size(2) + (1 - cutout_size[0] % 2), size=[x.size(0), 1, 1], device=x.device)
    set_seed_DiffAug(param)
    offset_y = torch.randint(0, x.size(3) + (1 - cutout_size[1] % 2), size=[x.size(0), 1, 1], device=x.device)
    if param.Siamese:
        offset_x[:] = offset_x.clone()[0]
        offset_y[:] = offset_y.clone()[0]
    grid_batch, grid_x, grid_y = torch.meshgrid(torch.arange(x.size(0), dtype=torch.long, device=x.device), torch.arange(cutout_size[0], dtype=torch.long, device=x.device), torch.arange(cutout_size[1], dtype=torch.long, device=x.device), indexing='ij')
    grid_x = torch.clamp(grid_x + offset_x - cutout_size[0] // 2, min=0, max=x.size(2) - 1)
    grid_y = torch.clamp(grid_y + offset_y - cutout_size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    x = x * mask.unsqueeze(1)
    return x

def rand_grayscale(x, param):
    prob = 0.2
    set_seed_DiffAug(param)
    randg = torch.rand(x.size(0), device=x.device)
    if param.Siamese:
        randg[:] = randg.clone()[0]
    return torch.where(randg < prob, x.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1), x)

def rand_solarize(x, param, threshold=128):
    prob = 0.5
    set_seed_DiffAug(param)
    rands = torch.rand(x.size(0), device=x.device)
    if param.Siamese:
        rands[:] = rands.clone()[0]
    mask = x < threshold
    x[mask] = 255 - x[mask]
    return x

def get_avg_images(syn_images, syn_labels, real_labels=None, img_per_class=10, ret='pil'):
    images = torch.tensor([], dtype=torch.float32)
    labels = torch.tensor([], dtype=torch.int64)
    ori_labels = torch.tensor([], dtype=torch.int64)
    for i in range(0, len(syn_labels), img_per_class):
        group_images = syn_images[i:i + img_per_class]
        avg_image = torch.mean(group_images, dim=0)
        images = torch.cat([images, avg_image.unsqueeze(0).cpu()], dim=0)
        labels = torch.cat([labels, syn_labels[i].unsqueeze(0).cpu()], dim=0)
        if real_labels is not None:
            ori_labels = torch.cat([ori_labels, real_labels[i].unsqueeze(0).cpu()], dim=0)
    if ret == 'pil':
        pil_images = []
        for idx, tensor in enumerate(images):
            pil_image = transforms.ToPILImage()(tensor)
            pil_images.append(pil_image)
        if real_labels is not None:
            return (pil_images, labels, ori_labels)
        else:
            return (pil_images, labels)
    elif ret == 'tensor':
        if real_labels is not None:
            return (images, labels, ori_labels)
        else:
            return (images, labels)
    else:
        raise ValueError("ret should be either 'pil' or 'tensor'")
AUGMENT_FNS = {'color': [rand_brightness, rand_saturation, rand_contrast], 'crop': [rand_crop], 'cutout': [rand_cutout], 'flip': [rand_flip], 'scale': [rand_scale], 'rotate': [rand_rotate], 'grayscale': [rand_grayscale], 'solarize': [rand_solarize]}

def vector_update_to_state_dict(model_state_dict, vector_update):
    model_param = deepcopy(model_state_dict)
    for name, param in model_state_dict.items():
        param_ = vector_update[start_idx:start_idx + len(param.data.view(-1))].reshape(param.data.shape)
        start_idx = start_idx + len(param.data.view(-1))
        model_param[name] = param.data + param_
    return model_param

def parameters_dict_to_vector_flt(net_dict) -> torch.Tensor:
    vec = []
    for key, param in net_dict.items():
        if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
            continue
        vec.append(param.view(-1))
    return torch.cat(vec)

def compute_cosine_similarity(vector1, vector2):
    """"""
    if vector1.device != vector2.device:
        vector2 = vector2.to(vector1.device)
    if vector1.shape != vector2.shape:
        raise ValueError('Error')
    dot_product = torch.dot(vector1, vector2)
    norm1 = torch.norm(vector1, p=2)
    norm2 = torch.norm(vector2, p=2)
    if norm1 == 0 or norm2 == 0:
        return torch.tensor(0.0, device=vector1.device)
    cosine_sim = dot_product / (norm1 * norm2)
    cosine_sim = torch.clamp(cosine_sim, -1.0, 1.0)
    return cosine_sim

def model_gradients_to_vector(model, device=None):
    """"""
    if device is None:
        device = next(model.parameters()).device
    gradient_list = []
    state_dict = model.state_dict()
    for name, param_value in state_dict.items():
        try:
            param_obj = model.get_parameter(name)
            if param_obj.grad is not None:
                gradient_list.append(param_obj.grad.view(-1))
            else:
                gradient_list.append(torch.zeros_like(param_value.view(-1)))
        except AttributeError:
            gradient_list.append(torch.zeros_like(param_value.view(-1)))
    gradient_vector = torch.cat(gradient_list, dim=0).to(device)
    return gradient_vector

def model_to_vector(model, include_buffers=False):
    """"""
    param_list = []
    if include_buffers:
        state_dict = model.state_dict()
        for name, param in state_dict.items():
            param_list.append(param.view(-1))
    else:
        for param in model.parameters():
            param_list.append(param.data.view(-1))
    if param_list:
        param_vector = torch.cat(param_list)
    else:
        param_vector = torch.tensor([])
    return param_vector

def vector_to_model_parameters(param_vector, model, original_model=None, include_statistics=False):
    """"""
    temp_state_dict = model.state_dict()
    param_ptr = 0
    for name, param_value in temp_state_dict.items():
        param_numel = param_value.numel()
        is_stat_param = 'running' in name or 'num_batches' in name
        if is_stat_param and (not include_statistics):
            if original_model is not None:
                original_state_dict = original_model.state_dict()
                temp_state_dict[name].copy_(original_state_dict[name])
        elif param_ptr + param_numel <= len(param_vector):
            param_update = param_vector[param_ptr:param_ptr + param_numel]
            temp_state_dict[name].copy_(param_update.view(param_value.shape))
            param_ptr += param_numel
    model.load_state_dict(temp_state_dict)
    return model
