import logging
import random
from collections import defaultdict
import numpy as np
from torchvision import datasets, transforms
from param_managers.data_related_params import dataset_related_params
from data_utils.get_tinyimagenet import TinyImageNetDataset, TinyImageNetPaths, select_subset_classes
dataset = dataset_related_params.dataset
dataset_path = dataset_related_params.dataset_path
seed = dataset_related_params.seed
dirichlet_alpha = dataset_related_params.dirichlet_alpha
num_classes = dataset_related_params.num_classes
random.seed(seed)
np.random.seed(seed)

class DataProcessing:

    def __init__(self):
        self.train_dataset = None
        self.test_dataset = None
        self.syn_dataset = None
        self.local_dists = dict()
        self.selected_classes = None
        self.class_mapping = None
        self._load_data()

    def _load_data(self):
        if dataset == 'cifar10':
            transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))])
            transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))])
            transform_syn = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))])
            self.train_dataset = datasets.CIFAR10(dataset_path, train=True, download=False, transform=transform_train)
            self.test_dataset = datasets.CIFAR10(dataset_path, train=False, download=False, transform=transform_test)
            self.syn_dataset = datasets.CIFAR10(dataset_path, train=True, download=False, transform=transform_syn)
        elif dataset == 'cifar100':
            transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
            transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
            transform_syn = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
            self.train_dataset = datasets.CIFAR100(dataset_path, train=True, download=False, transform=transform_train)
            self.test_dataset = datasets.CIFAR100(dataset_path, train=False, download=False, transform=transform_test)
            self.syn_dataset = datasets.CIFAR100(dataset_path, train=True, download=False, transform=transform_syn)
        elif dataset == 'tinyimagenet':
            transform_train = transforms.Compose([transforms.RandomCrop(64, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            transform_test = transforms.Compose([transforms.Resize(64), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            transform_syn = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            tinp = TinyImageNetPaths(dataset_path, download=False)
            if num_classes < 200:
                self.selected_classes, self.class_mapping = select_subset_classes(tinp, seed, num_classes=num_classes)
            else:
                self.selected_classes = list(range(200))
                self.class_mapping = {i: i for i in range(200)}
            self.train_dataset = TinyImageNetDataset(root_dir=dataset_path, mode='train', transform=transform_train, selected_classes=self.selected_classes, class_mapping=self.class_mapping)
            self.test_dataset = TinyImageNetDataset(root_dir=dataset_path, mode='val', transform=transform_test, selected_classes=self.selected_classes, class_mapping=self.class_mapping)
            self.syn_dataset = TinyImageNetDataset(root_dir=dataset_path, mode='train', transform=transform_syn, selected_classes=self.selected_classes, class_mapping=self.class_mapping)
            all_labels = set()
            for i in range(len(self.train_dataset)):
                _, label = self.train_dataset[i]
                all_labels.add(label)

    def get_img_classes(self):
        """
        Get image indices grouped by class.
        :return: dict(label: int, indices: list[int])
        """
        img_classes = {label: [] for label in range(num_classes)}
        for ind, x in enumerate(self.train_dataset):
            _, label = x
            if 0 <= label < num_classes:
                img_classes[label].append(ind)
            elif dataset == 'tinyimagenet' and self.class_mapping:
                if label in self.class_mapping:
                    mapped_label = self.class_mapping[label]
                    if 0 <= mapped_label < num_classes:
                        img_classes[mapped_label].append(ind)
                        break
        img_classes = {k: v for k, v in img_classes.items() if v}
        return img_classes

    def sample_dirichlet_train_data(self, num_clients):
        """
        :param num_clients:
        :return: dict(client_id: int, indices: list[int])
        """
        img_classes = self.get_img_classes()
        class_size = len(img_classes[0])
        per_participant_list = defaultdict(list)
        no_classes = len(img_classes.keys())
        for n in range(no_classes):
            random.shuffle(img_classes[n])
            sampled_probabilities = class_size * np.random.dirichlet(np.array(num_clients * [dirichlet_alpha]))
            for user in range(num_clients):
                no_imgs = int(round(sampled_probabilities[user]))
                sampled_list = img_classes[n][:min(len(img_classes[n]), no_imgs)]
                per_participant_list[user].extend(sampled_list)
                img_classes[n] = img_classes[n][min(len(img_classes[n]), no_imgs):]
        print('Data split:')
        labels = np.array(self.train_dataset.targets)
        for i, client in per_participant_list.items():
            split = np.sum(labels[client].reshape(1, -1) == np.arange(no_classes).reshape(-1, 1), axis=1)
            self.local_dists[i] = split
            print(' - Client {}: {}'.format(i, split))
        print()
        return per_participant_list

    def _validate_allocation(self, per_participant_list, num_clients, num_classes):
        """Validate data allocation results."""
        all_labels = []
        for i in range(len(self.train_dataset)):
            _, label = self.train_dataset[i]
            all_labels.append(label)
        all_labels = np.array(all_labels)
        total_samples = 0
        empty_clients = 0
        for client_id, indices in per_participant_list.items():
            if len(indices) == 0:
                empty_clients += 1
                continue
            total_samples += len(indices)
            client_labels = all_labels[indices]
            class_counts = np.bincount(client_labels, minlength=num_classes)
            non_zero_classes = np.where(class_counts > 0)[0]
        if total_samples != len(self.train_dataset):
            pass

    def analyze_client_distribution(self, per_participant_list):
        """
        Analyze client data distribution and write it to logs.
        :param per_participant_list: output returned by sample_dirichlet_train_data
        """
        labels = np.array(self.train_dataset.targets)
        no_classes = len(set(labels))
        logging.info('=' * 60)
        logging.info('CLIENT DATA DISTRIBUTION ANALYSIS')
        logging.info('=' * 60)
        MIN_SAMPLES_THRESHOLD = 64
        client_rich_classes_counts = []
        rich_class_sample_counts = []
        for client_id, indices in per_participant_list.items():
            if len(indices) == 0:
                logging.warning(f'Client {client_id} has no data!')
                continue
            client_labels = labels[indices]
            unique_classes, class_counts = np.unique(client_labels, return_counts=True)
            rich_classes = []
            rich_counts = []
            for class_id, count in zip(unique_classes, class_counts):
                if count > MIN_SAMPLES_THRESHOLD:
                    rich_classes.append(class_id)
                    rich_counts.append(count)
                    rich_class_sample_counts.append(count)
            rich_class_count = len(rich_classes)
            client_rich_classes_counts.append(rich_class_count)
            logging.info(f'\nClient {client_id}:')
            logging.info(f'  Total samples: {len(indices)}')
            logging.info(f'  Classes with >{MIN_SAMPLES_THRESHOLD} samples: {rich_class_count}')
            if rich_class_count > 0:
                avg_samples = np.mean(rich_counts)
                std_samples = np.std(rich_counts) if len(rich_counts) > 1 else 0
                logging.info(f'  Avg samples per rich class: {avg_samples:.1f} ± {std_samples:.1f}')
                sorted_indices = np.argsort(rich_counts)[::-1]
                display_limit = min(5, len(rich_classes))
                logging.info(f'  Top {display_limit} rich classes:')
                for i in range(display_limit):
                    idx = sorted_indices[i]
                    class_id = rich_classes[idx]
                    count = rich_counts[idx]
                    percentage = count / len(indices) * 100
                    logging.info(f'    Class {class_id}: {count} samples ({percentage:.1f}%)')
                if len(rich_classes) > display_limit:
                    logging.info(f'    ... and {len(rich_classes) - display_limit} more classes')
            small_sample_total = sum((count for count in class_counts if count <= MIN_SAMPLES_THRESHOLD))
            small_sample_classes = sum((1 for count in class_counts if count <= MIN_SAMPLES_THRESHOLD))
            if small_sample_classes > 0:
                logging.info(f'  Small classes (≤{MIN_SAMPLES_THRESHOLD}): {small_sample_classes} classes, {small_sample_total} samples')
        logging.info('\n' + '=' * 60)
        logging.info('CORE STATISTICS FOR CLASSES WITH >{} SAMPLES'.format(MIN_SAMPLES_THRESHOLD))
        logging.info('=' * 60)
        if client_rich_classes_counts and rich_class_sample_counts:
            avg_rich_classes_per_client = np.mean(client_rich_classes_counts)
            std_rich_classes_per_client = np.std(client_rich_classes_counts)
            avg_samples_per_rich_class = np.mean(rich_class_sample_counts)
            std_samples_per_rich_class = np.std(rich_class_sample_counts)
            median_rich_classes_per_client = np.median(client_rich_classes_counts)
            median_samples_per_rich_class = np.median(rich_class_sample_counts)
            logging.info(f'1. Average rich classes per client (>={MIN_SAMPLES_THRESHOLD} samples):')
            logging.info(f'   Mean: {avg_rich_classes_per_client:.1f} ± {std_rich_classes_per_client:.1f}')
            logging.info(f'   Median: {median_rich_classes_per_client:.1f}')
            logging.info(f'   Range: [{np.min(client_rich_classes_counts)}, {np.max(client_rich_classes_counts)}]')
            logging.info(f'\n2. Average samples per rich class (>={MIN_SAMPLES_THRESHOLD} samples):')
            logging.info(f'   Mean: {avg_samples_per_rich_class:.1f} ± {std_samples_per_rich_class:.1f}')
            logging.info(f'   Median: {median_samples_per_rich_class:.1f}')
            logging.info(f'   Range: [{np.min(rich_class_sample_counts)}, {np.max(rich_class_sample_counts)}]')
            logging.info(f'\n3. Distribution of rich classes per client:')
            unique_counts, count_freq = np.unique(client_rich_classes_counts, return_counts=True)
            for count_val, freq in zip(unique_counts, count_freq):
                percentage = freq / len(client_rich_classes_counts) * 100
                logging.info(f'   {count_val} rich classes: {freq} clients ({percentage:.1f}%)')
        else:
            logging.warning(f'No classes found with >{MIN_SAMPLES_THRESHOLD} samples in any client!')
        logging.info('\n' + '=' * 60)
        logging.info('SUPPLEMENTARY STATISTICS')
        logging.info('=' * 60)
        total_samples = sum((len(indices) for indices in per_participant_list.values()))
        active_clients = sum((1 for indices in per_participant_list.values() if len(indices) > 0))
        logging.info(f'Total clients: {len(per_participant_list)}')
        logging.info(f'Active clients (with data): {active_clients}')
        logging.info(f'Total samples allocated: {total_samples}')
        if active_clients > 0:
            logging.info(f'Average samples per client: {total_samples / active_clients:.1f}')
        all_indices = []
        for indices in per_participant_list.values():
            all_indices.extend(indices)
        if all_indices:
            all_labels = labels[all_indices]
            global_class_counts = np.bincount(all_labels, minlength=no_classes)
            global_rich_classes = sum((1 for count in global_class_counts if count > MIN_SAMPLES_THRESHOLD))
            total_global_samples = np.sum(global_class_counts)
            logging.info(f'\nGlobal statistics:')
            logging.info(f'Classes with >{MIN_SAMPLES_THRESHOLD} samples globally: {global_rich_classes}/{no_classes}')
            logging.info(f'Total samples in rich classes: {sum((count for count in global_class_counts if count > MIN_SAMPLES_THRESHOLD))}')
            logging.info(f'Percentage of samples in rich classes: {sum((count for count in global_class_counts if count > MIN_SAMPLES_THRESHOLD)) / total_global_samples * 100:.1f}%')
        client_sample_counts = [len(indices) for indices in per_participant_list.values() if len(indices) > 0]
        if client_sample_counts:
            logging.info('\nClient sample count statistics:')
            logging.info(f'  Min samples per client: {np.min(client_sample_counts)}')
            logging.info(f'  Max samples per client: {np.max(client_sample_counts)}')
            logging.info(f'  Mean samples per client: {np.mean(client_sample_counts):.1f}')
            logging.info(f'  Std samples per client: {np.std(client_sample_counts):.1f}')
        logging.info('\n' + '=' * 60)
        logging.info('SUMMARY')
        logging.info('=' * 60)
        if client_rich_classes_counts and rich_class_sample_counts:
            logging.info(f'• On average, each client has {avg_rich_classes_per_client:.1f} classes with >{MIN_SAMPLES_THRESHOLD} samples')
            logging.info(f'• Each such class has on average {avg_samples_per_rich_class:.1f} samples per client')
            logging.info(f'• {len([x for x in client_rich_classes_counts if x == 0])} clients have NO classes with >{MIN_SAMPLES_THRESHOLD} samples')
            logging.info(f'• {len([x for x in client_rich_classes_counts if x >= 3])} clients have at least 3 classes with >{MIN_SAMPLES_THRESHOLD} samples')

    def construct_public_dataset(self, pub_size=100, iid=True):
        """
        Build a public dataset.
        :param pub_size: public dataset size
        :param iid: whether to sample in an IID manner
        :return: list of public dataset indices
        """
        img_classes = self.get_img_classes()
        actual_num_classes = len(img_classes)
        if actual_num_classes == 0:
            return []
        pub_indices = []
        if iid:
            samples_per_class = max(1, pub_size // actual_num_classes)
            remaining = pub_size - samples_per_class * actual_num_classes
        else:
            probabilities = np.random.dirichlet(alpha=np.array([dirichlet_alpha] * actual_num_classes))
            samples_per_class = (probabilities * pub_size).astype(int)
            remaining = pub_size - samples_per_class.sum()
        if remaining > 0:
            extra_classes = np.random.choice(range(actual_num_classes), remaining, replace=True)
            for class_idx in extra_classes:
                samples_per_class[class_idx] += 1
        class_keys = sorted(img_classes.keys())
        for i, class_idx in enumerate(class_keys):
            class_indices = img_classes[class_idx]
            random.shuffle(class_indices)
            num_samples = samples_per_class[i] if isinstance(samples_per_class, np.ndarray) else samples_per_class
            if num_samples > 0:
                selected = class_indices[:min(num_samples, len(class_indices))]
                pub_indices.extend(selected)
        return pub_indices
if __name__ == '__main__':
    data_processing = DataProcessing()
    data_per_client = data_processing.sample_dirichlet_train_data(num_clients=10)
    pub_indices = data_processing.construct_public_dataset(pub_size=100, iid=False)
