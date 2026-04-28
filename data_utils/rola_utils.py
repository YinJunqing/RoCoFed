import copy
import numpy as np

def avg_params(params, lengths=None):
    if lengths is None:
        lengths = [1] * len(params)
    total_length = np.sum(lengths)
    result = copy.deepcopy(params[0])
    for ky in result.keys():
        result[ky] = sum((param[ky] * (length / total_length) for param, length in zip(params, lengths)))
    return result

def minus_params(para1, multiplier, para2):
    result = copy.deepcopy(para1)
    for ky in result.keys():
        if 'weight' in ky or 'bias' in ky:
            result[ky] = para1[ky] - para2[ky] * multiplier
    return result

def extract_layer(params):
    return [param.flatten().unsqueeze(0) for ky, param in params.items() if 'weight' in ky or 'bias' in ky]

def grad_tensor_to_dict_list(grad_tensor, model_template):
    """"""
    n_clients = grad_tensor.shape[0]
    dict_list = []
    param_info = []
    for name, param in model_template.named_parameters():
        if 'weight' in name or 'bias' in name:
            param_info.append({'name': name, 'shape': param.shape, 'size': param.numel()})
    for client_idx in range(n_clients):
        client_grad_flat = grad_tensor[client_idx]
        client_param_dict = {}
        start_idx = 0
        for info in param_info:
            param_size = info['size']
            param_shape = info['shape']
            param_name = info['name']
            param_grad = client_grad_flat[start_idx:start_idx + param_size]
            param_grad_reshaped = param_grad.reshape(param_shape)
            client_param_dict[param_name] = param_grad_reshaped
            start_idx += param_size
        dict_list.append(client_param_dict)
    return dict_list

def get_client_parameters(last_rnd_Mg_param, client_grad_dict):
    """"""
    client_params = {}
    for key in last_rnd_Mg_param.keys():
        if key in client_grad_dict:
            client_params[key] = last_rnd_Mg_param[key] + client_grad_dict[key]
        else:
            client_params[key] = last_rnd_Mg_param[key]
    return client_params
