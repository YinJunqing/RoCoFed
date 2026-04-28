import torch.nn.functional as F
from param_managers.common_params import common_params

def test(data_source, model):
    model.eval()
    total_loss = 0
    correct = 0
    data_iterator = data_source
    num_data = 0.0
    for batch_id, batch in enumerate(data_iterator):
        data, targets = batch
        data, targets = (data.to(common_params.device), targets.to(common_params.device))
        output = model(data)
        total_loss += F.cross_entropy(output, targets, reduction='sum').item()
        pred = output.data.max(1)[1]
        correct += pred.eq(targets.data.view_as(pred)).cpu().sum().item()
        num_data += output.size(0)
    total_error = round((float(num_data) - float(correct)) / float(num_data), 4)
    total_l = round(total_loss / float(num_data), 4)
    model.train()
    return (total_l, total_error)
