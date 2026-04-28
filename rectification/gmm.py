import torch
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture
import numpy as np
from param_managers.common_params import common_params
from param_managers.data_related_params import dataset_related_params

class GMMBasedAssignment:

    def __init__(self, n_components, max_iter=100, random_state=dataset_related_params.seed):
        self.n_components = n_components
        self.max_iter = max_iter
        self.random_state = random_state
        self.gmm = None
        self.is_fitted = False
        self.device = common_params.device

    def _initialize_gmm(self, features):
        """"""
        self.gmm = GaussianMixture(n_components=self.n_components, max_iter=self.max_iter, random_state=self.random_state, covariance_type='spherical')
        self.gmm.init_params = 'kmeans'

    def fit_gmm(self, features, cluster_labels=None):
        """"""
        if self.gmm is None:
            self._initialize_gmm(features)
        features_np = features.cpu().numpy() if torch.is_tensor(features) else features
        if cluster_labels is not None:
            cluster_labels_np = cluster_labels.cpu().numpy() if torch.is_tensor(cluster_labels) else cluster_labels
            self._weighted_em(features_np, cluster_labels_np)
        else:
            self.gmm.fit(features_np)
        self.is_fitted = True
        return self.gmm

    def _weighted_em(self, features, weights):
        """"""
        n_samples, feature_dim = features.shape
        n_components = self.n_components
        if not hasattr(self.gmm, 'weights_'):
            self.gmm.fit(features)
        for iteration in range(self.max_iter):
            weighted_resp = weights * self.gmm.weights_
            weighted_resp_sum = weighted_resp.sum(axis=1, keepdims=True)
            weighted_resp = weighted_resp / (weighted_resp_sum + 1e-08)
            resp_sum = weighted_resp.sum(axis=0) + 10 * np.finfo(weights.dtype).eps
            for k in range(n_components):
                if resp_sum[k] > 1e-06:
                    self.gmm.means_[k] = np.sum(weighted_resp[:, k:k + 1] * features, axis=0) / resp_sum[k]
            avg_dist2 = np.zeros(n_components)
            for k in range(n_components):
                diff = features - self.gmm.means_[k]
                avg_dist2[k] = np.sum(weighted_resp[:, k] * np.sum(diff * diff, axis=1)) / resp_sum[k]
            self.gmm.covariances_ = avg_dist2
            self.gmm.precisions_cholesky_ = 1.0 / np.sqrt(self.gmm.covariances_)
            self.gmm.weights_ = resp_sum / n_samples

    def compute_posterior_probabilities(self, features):
        """"""
        if not self.is_fitted or self.gmm is None:
            raise ValueError('Error')
        features_np = features.cpu().numpy() if torch.is_tensor(features) else features
        log_prob = self.gmm._estimate_log_prob(features_np)
        log_weights = np.log(self.gmm.weights_)
        weighted_log_prob = log_prob + log_weights
        max_vals = np.max(weighted_log_prob, axis=1, keepdims=True)
        shifted = weighted_log_prob - max_vals
        exp_shifted = np.exp(shifted)
        sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)
        log_sum_exp = np.log(sum_exp) + max_vals
        log_resp = weighted_log_prob - log_sum_exp
        posterior_probs = np.exp(log_resp)
        return torch.from_numpy(posterior_probs).float().to(self.device)

def gmm_based_assignment(features, cluster_labels, hyper_params, gmm_model=None):
    """"""
    if gmm_model is None:
        gmm_model = GMMBasedAssignment(n_components=cluster_labels.shape[1])
    features = features.to(common_params.device)
    cluster_labels = cluster_labels.to(common_params.device)
    gmm_model.fit_gmm(features, cluster_labels)
    posterior_probs = gmm_model.compute_posterior_probabilities(features)
    posterior_probs = posterior_probs.to(common_params.device)
    gmm_means = gmm_model.gmm.means_
    centers = torch.from_numpy(gmm_means).float().to(common_params.device)
    centers = F.normalize(centers, dim=1)
    if 'temp' in hyper_params and hyper_params['temp'] != 1.0:
        posterior_probs = F.softmax(posterior_probs / hyper_params['temp'], dim=1)
    context_assignments = posterior_probs.to(common_params.device)
    centers = centers.to(common_params.device)
    return (context_assignments, centers, gmm_model)
