from data_utils.rola_utils import *

class FedRoLA_LASI:

    def __init__(self):
        self.alpha = {}
        self.beta = {}
        self.round = 0
        self.alpha_client = {}
        self.beta_client = {}

    def get_disc(self, round_num):
        h_param = 0.1
        return 2 / (1 + np.exp(-h_param * round_num)) - 1

    def get_prob(self):
        total_counts = np.array(list(self.alpha.values())) + np.array(list(self.beta.values()))
        probs = np.array(list(self.alpha.values())) / total_counts
        return probs / np.sum(probs)

    def detect(self, last_param, params, lens, uids):
        grads = [minus_params(para, 1, last_param) for para in params]
        avg_grad = avg_params(grads)
        avg_grad_layer = extract_layer(avg_grad)
        extracted_layers = [extract_layer(grad) for grad in grads]
        num_layer = len(extracted_layers[0])
        if not self.alpha:
            self.alpha = {i: 1 for i in range(num_layer)}
            self.beta = {i: 0 for i in range(num_layer)}
        for uid in uids:
            if uid not in self.alpha_client:
                self.alpha_client[uid] = 1
                self.beta_client[uid] = 1
        current_prob = self.get_prob()
        chosen_layers = np.random.choice(range(num_layer), 3, replace=False, p=current_prob)
        finds = {}
        for layer_idx in chosen_layers:
            sims = [F.cosine_similarity(avg_grad_layer[layer_idx], layer[layer_idx], dim=1) for layer in extracted_layers]
            threshold = 0.9
            bad_ids = []
            stop = False
            while not stop:
                find = [i for i, sim in enumerate(sims) if sim >= threshold]
                proportion = len(find) / len(uids)
                if proportion < 0.5:
                    bad_ids = find
                    stop = True
                    self.alpha[layer_idx] += 1
                if threshold <= 0:
                    bad_ids = []
                    stop = True
                    self.beta[layer_idx] += 1
                threshold -= 0.1
            for uid in bad_ids:
                finds[uid] = finds.get(uid, 0) + 1
        general_finds = finds
        finds = []
        vote_num = 3
        while not finds and vote_num >= 0:
            finds = [uids[key] for key in general_finds if general_finds[key] >= vote_num]
            vote_num -= 1
        for uid in uids:
            if uid in finds:
                self.beta_client[uid] += 1
            else:
                self.alpha_client[uid] += 1
        bad_ids = []
        pure_params, pure_lens = ([], [])
        for i, gid in enumerate(uids):
            prob = self.alpha_client[gid] / (self.alpha_client[gid] + self.beta_client[gid])
            if gid in finds:
                prob *= self.get_disc(self.round)
                bad_ids.append(gid)
            pure_params.append(params[i])
            pure_lens.append(lens[i] * prob)
        result = avg_params(pure_params, pure_lens)
        self.round += 1
        return (result, bad_ids)

class FedRoLA_PCSI:

    def __init__(self):
        self.alpha = {}
        self.beta = {}
        self.round = 0
        self.alpha_client = {}
        self.beta_client = {}

    def get_disc(self, round_num):
        h_param = 0.1
        return 2 / (1 + np.exp(-h_param * round_num)) - 1

    def get_prob(self):
        total_counts = np.array(list(self.alpha.values())) + np.array(list(self.beta.values()))
        probs = np.array(list(self.alpha.values())) / total_counts
        return probs / np.sum(probs)

    def detect(self, last_param, params, lens, uids):
        grads = [minus_params(para, 1, last_param) for para in params]
        extracted_layers = [extract_layer(grad) for grad in grads]
        num_layer = len(extracted_layers[0])
        if not self.alpha:
            self.alpha = {i: 1 for i in range(num_layer)}
            self.beta = {i: 0 for i in range(num_layer)}
        for uid in uids:
            if uid not in self.alpha_client:
                self.alpha_client[uid] = 1
                self.beta_client[uid] = 1
        current_prob = self.get_prob()
        chosen_layers = np.random.choice(range(num_layer), 3, replace=False, p=current_prob)
        finds = {}
        for layer_idx in chosen_layers:
            sims = np.zeros((len(extracted_layers), len(extracted_layers)))
            for i in range(len(extracted_layers)):
                for j in range(i + 1, len(extracted_layers)):
                    gsim = F.cosine_similarity(extracted_layers[i][layer_idx], extracted_layers[j][layer_idx], dim=1).item()
                    sims[i][j] = sims[j][i] = gsim
            mean_sims = [np.mean(sorted(sims[i], reverse=True)[:2]) for i in range(len(extracted_layers))]
            threshold = 0.9
            bad_ids = []
            stop = False
            while not stop:
                find = [i for i, sim in enumerate(mean_sims) if sim >= threshold]
                proportion = len(find) / len(uids)
                if proportion < 0.5:
                    bad_ids = find
                    stop = True
                    self.alpha[layer_idx] += 1
                if threshold <= 0:
                    bad_ids = []
                    stop = True
                    self.beta[layer_idx] += 1
                threshold -= 0.1
            for uid in bad_ids:
                finds[uid] = finds.get(uid, 0) + 1
        general_finds = finds
        finds = []
        vote_num = 3
        while not finds and vote_num >= 0:
            finds = [uids[key] for key, count in general_finds.items() if count >= vote_num]
            vote_num -= 1
        for uid in uids:
            if uid in finds:
                self.beta_client[uid] += 1
            else:
                self.alpha_client[uid] += 1
        bad_ids = []
        pure_params, pure_lens = ([], [])
        for i, gid in enumerate(uids):
            prob = self.alpha_client[gid] / (self.alpha_client[gid] + self.beta_client[gid])
            if gid in finds:
                prob *= self.get_disc(self.round)
                bad_ids.append(gid)
            pure_params.append(params[i])
            pure_lens.append(lens[i] * prob)
        result = avg_params(pure_params, pure_lens)
        self.round += 1
        return (result, bad_ids)
