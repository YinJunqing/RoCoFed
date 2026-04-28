import torch
import gc

def clean_cuda_memory():
    """"""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        try:
            from fl_recipe.common_params import common_params
            device_id = common_params.device
        except:
            device_id = torch.cuda.current_device()
        alloc = torch.cuda.memory_allocated(device_id) / 1000000000.0
        cached = torch.cuda.memory_reserved(device_id) / 1000000000.0
        device_name = torch.cuda.get_device_name(device_id)
