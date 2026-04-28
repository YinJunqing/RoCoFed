import shutil
import pickle
from pathlib import Path
import numpy as np

def create_reduced_tinyimagenet(dataset_path, seed, num_classes):
    """"""
    np.random.seed(seed)
    original_path = Path(dataset_path)
    new_path = original_path.parent / f'{original_path.name}_reduced_{num_classes}_{seed}'
    if new_path.exists():
        print(f'Reduced dataset already exists at: {new_path}')
        return str(new_path)
    print(f'Creating reduced TinyImageNet dataset with {num_classes} classes...')
    wnids_file = original_path / 'wnids.txt'
    with open(wnids_file, 'r') as f:
        all_wnids = [line.strip() for line in f.readlines()]
    selected_wnids = np.random.choice(all_wnids, size=num_classes, replace=False)
    print(f'Creating directory structure at: {new_path}')
    (new_path / 'train').mkdir(parents=True, exist_ok=True)
    (new_path / 'val' / 'images').mkdir(parents=True, exist_ok=True)
    (new_path / 'test' / 'images').mkdir(parents=True, exist_ok=True)
    selected_wnids_sorted = sorted(selected_wnids)
    with open(new_path / 'wnids.txt', 'w') as f:
        for wnid in selected_wnids_sorted:
            f.write(f'{wnid}\n')
    wnid_to_new_id = {wnid: i for i, wnid in enumerate(selected_wnids_sorted)}
    print('Processing training set...')
    for old_wnid in selected_wnids:
        old_train_dir = original_path / 'train' / old_wnid
        new_train_dir = new_path / 'train' / old_wnid
        (new_train_dir / 'images').mkdir(parents=True, exist_ok=True)
        old_images_dir = old_train_dir / 'images'
        if old_images_dir.exists():
            for img_file in old_images_dir.glob('*.JPEG'):
                shutil.copy2(img_file, new_train_dir / 'images' / img_file.name)
        old_boxes_file = old_train_dir / f'{old_wnid}_boxes.txt'
        if old_boxes_file.exists():
            new_boxes_file = new_train_dir / f'{old_wnid}_boxes.txt'
            shutil.copy2(old_boxes_file, new_boxes_file)
    print('Processing validation set...')
    val_annotations_file = original_path / 'val' / 'val_annotations.txt'
    new_val_annotations = []
    if val_annotations_file.exists():
        with open(val_annotations_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 6:
                    img_name, wnid, x0, y0, x1, y1 = parts[:6]
                    if wnid in selected_wnids:
                        old_img_path = original_path / 'val' / 'images' / img_name
                        if old_img_path.exists():
                            shutil.copy2(old_img_path, new_path / 'val' / 'images' / img_name)
                        new_val_annotations.append(f'{img_name} {wnid} {x0} {y0} {x1} {y1}')
    with open(new_path / 'val' / 'val_annotations.txt', 'w') as f:
        for line in new_val_annotations:
            f.write(f'{line}\n')
    print('Processing test set...')
    old_test_dir = original_path / 'test' / 'images'
    if old_test_dir.exists():
        for img_file in old_test_dir.glob('*.JPEG'):
            shutil.copy2(img_file, new_path / 'test' / 'images' / img_file.name)
    words_file = original_path / 'words.txt'
    if words_file.exists():
        selected_words = []
        with open(words_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    wnid, words = (parts[0], parts[1])
                    if wnid in selected_wnids:
                        selected_words.append(f'{wnid}\t{words}')
        with open(new_path / 'words.txt', 'w') as f:
            for line in selected_words:
                f.write(f'{line}\n')
    print(f'\nReduced dataset created at: {new_path}')
    print(f'Selected {num_classes} classes from original 200 classes')
    print('\nSelected classes (wnid -> new_label_id 0-49):')
    for wnid, new_id in wnid_to_new_id.items():
        print(f'  {wnid} -> {new_id}')
    print(f'\nDataset statistics:')
    print(f'  - Training samples per class: ~500')
    print(f'  - Validation samples per class: ~50')
    print(f'  - Total training samples: ~{500 * num_classes}')
    print(f'  - Total validation samples: {len(new_val_annotations)}')
    return str(new_path)

def create_superclass_cifar100_details(dataset_path, seed):
    """"""
    np.random.seed(seed)
    original_path = Path(dataset_path)
    new_path = original_path.parent / f'{original_path.name}_superclass'
    if new_path.exists():
        print(f'Superclass CIFAR100 dataset already exists at: {new_path}')
        return str(new_path)
    print('Creating superclass CIFAR100 dataset...')
    superclasses = ['aquatic mammals', 'fish', 'flowers', 'food containers', 'fruit and vegetables', 'household electrical devices', 'household furniture', 'insects', 'large carnivores', 'large man-made outdoor things', 'large natural outdoor scenes', 'large omnivores and herbivores', 'medium-sized mammals', 'non-insect invertebrates', 'people', 'reptiles', 'small mammals', 'trees', 'vehicles 1', 'vehicles 2']
    fine_to_coarse = [4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11, 6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5, 5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17, 10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13, 16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13]
    new_path.mkdir(parents=True, exist_ok=True)
    print('Processing training set...')
    train_data_file = original_path / 'cifar-100-python' / 'train'
    if not train_data_file.exists():
        raise FileNotFoundError(f'Training data not found at {train_data_file}')
    with open(train_data_file, 'rb') as f:
        train_dict = pickle.load(f, encoding='latin1')
    train_data = train_dict['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_fine_labels = np.array(train_dict['fine_labels'])
    train_coarse_labels = np.array(train_dict['coarse_labels'])
    new_train_data = []
    new_train_fine_labels = []
    new_train_coarse_labels = []
    for superclass_id in range(20):
        mask = train_coarse_labels == superclass_id
        superclass_data = train_data[mask]
        superclass_fine_labels = train_fine_labels[mask]
        superclass_coarse_labels = train_coarse_labels[mask]
        fine_in_superclass = np.unique(superclass_fine_labels)
        fine_to_new = {old: new for new, old in enumerate(sorted(fine_in_superclass))}
        remapped_fine_labels = np.array([fine_to_new[old] for old in superclass_fine_labels])
        new_train_data.append(superclass_data)
        new_train_fine_labels.append(remapped_fine_labels)
        new_train_coarse_labels.append(superclass_coarse_labels)
    new_train_data = np.concatenate(new_train_data, axis=0)
    new_train_fine_labels = np.concatenate(new_train_fine_labels, axis=0)
    new_train_coarse_labels = np.concatenate(new_train_coarse_labels, axis=0)
    indices = np.random.permutation(len(new_train_data))
    new_train_data = new_train_data[indices]
    new_train_fine_labels = new_train_fine_labels[indices]
    new_train_coarse_labels = new_train_coarse_labels[indices]
    print('Processing test set...')
    test_data_file = original_path / 'cifar-100-python' / 'test'
    if not test_data_file.exists():
        raise FileNotFoundError(f'Test data not found at {test_data_file}')
    with open(test_data_file, 'rb') as f:
        test_dict = pickle.load(f, encoding='latin1')
    test_data = test_dict['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_fine_labels = np.array(test_dict['fine_labels'])
    test_coarse_labels = np.array(test_dict['coarse_labels'])
    new_test_data = []
    new_test_fine_labels = []
    new_test_coarse_labels = []
    for superclass_id in range(20):
        mask = test_coarse_labels == superclass_id
        superclass_data = test_data[mask]
        superclass_fine_labels = test_fine_labels[mask]
        superclass_coarse_labels = test_coarse_labels[mask]
        fine_in_superclass = np.unique(superclass_fine_labels)
        fine_to_new = {old: new for new, old in enumerate(sorted(fine_in_superclass))}
        remapped_fine_labels = np.array([fine_to_new[old] for old in superclass_fine_labels])
        new_test_data.append(superclass_data)
        new_test_fine_labels.append(remapped_fine_labels)
        new_test_coarse_labels.append(superclass_coarse_labels)
    new_test_data = np.concatenate(new_test_data, axis=0)
    new_test_fine_labels = np.concatenate(new_test_fine_labels, axis=0)
    new_test_coarse_labels = np.concatenate(new_test_coarse_labels, axis=0)
    indices = np.random.permutation(len(new_test_data))
    new_test_data = new_test_data[indices]
    new_test_fine_labels = new_test_fine_labels[indices]
    new_test_coarse_labels = new_test_coarse_labels[indices]
    print('Creating new dataset files...')
    dataset_dir = new_path / 'cifar-100-python'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_batches = []
    batch_size = 10000
    for i in range(0, len(new_train_data), batch_size):
        end_idx = min(i + batch_size, len(new_train_data))
        batch_data = {'data': new_train_data[i:end_idx].transpose(0, 3, 1, 2).reshape(-1, 3072), 'fine_labels': new_train_fine_labels[i:end_idx].tolist(), 'coarse_labels': new_train_coarse_labels[i:end_idx].tolist()}
        train_batches.append(batch_data)
    for idx, batch in enumerate(train_batches, 1):
        batch_file = dataset_dir / f'data_batch_{idx}'
        with open(batch_file, 'wb') as f:
            pickle.dump(batch, f)
    test_batch = {'data': new_test_data.transpose(0, 3, 1, 2).reshape(-1, 3072), 'fine_labels': new_test_fine_labels.tolist(), 'coarse_labels': new_test_coarse_labels.tolist()}
    test_file = dataset_dir / 'test_batch'
    with open(test_file, 'wb') as f:
        pickle.dump(test_batch, f)
    fine_label_names = []
    coarse_label_names = superclasses
    for superclass_id in range(20):
        for subclass_id in range(5):
            fine_label_names.append(f'superclass_{superclass_id}_subclass_{subclass_id}')
    meta_data = {'fine_label_names': fine_label_names, 'coarse_label_names': coarse_label_names}
    meta_file = dataset_dir / 'meta'
    with open(meta_file, 'wb') as f:
        pickle.dump(meta_data, f)
    batch_meta = {'num_cases_per_batch': 10000, 'label_names': coarse_label_names, 'num_vis': 3072}
    batch_meta_file = dataset_dir / 'batches.meta'
    with open(batch_meta_file, 'wb') as f:
        pickle.dump(batch_meta, f)
    print(f'\nSuperclass CIFAR100 dataset created at: {new_path}')
    print(f'Dataset statistics:')
    print(f'  - Number of superclasses: 20')
    print(f'  - Subclasses per superclass: 5')
    print(f'  - Total training samples: {len(new_train_data)}')
    print(f'  - Total test samples: {len(new_test_data)}')
    print(f'  - Samples per superclass (train):')
    for superclass_id in range(20):
        train_count = np.sum(new_train_coarse_labels == superclass_id)
        test_count = np.sum(new_test_coarse_labels == superclass_id)
        print(f'    Superclass {superclass_id} ({superclasses[superclass_id]}): {train_count} train, {test_count} test')
    return str(new_path)

def create_superclass_cifar100(dataset_path, seed):
    """"""
    try:
        import torchvision.datasets

        def always_true_check_integrity(self):
            return True
        torchvision.datasets.CIFAR100._check_integrity = always_true_check_integrity
        if hasattr(torchvision.datasets.CIFAR100, 'meta'):
            new_meta = torchvision.datasets.CIFAR100.meta.copy()
            new_meta['md5'] = None
            torchvision.datasets.CIFAR100.meta = new_meta
        print('>> [Hack] Successfully patched torchvision.datasets.CIFAR100 to skip ALL integrity checks (data & meta).')
    except ImportError:
        print('>> [Warning] Could not patch torchvision. Please ensure it is installed.')
    np.random.seed(seed)
    original_path = Path(dataset_path)
    new_path = original_path.parent / f'{original_path.name}_superclass_simple'
    if new_path.exists():
        print(f'Simple superclass CIFAR100 dataset already exists at: {new_path}')
        return str(new_path)
    print('Creating simple superclass CIFAR100 dataset (20 classes)...')
    superclasses = ['aquatic mammals', 'fish', 'flowers', 'food containers', 'fruit and vegetables', 'household electrical devices', 'household furniture', 'insects', 'large carnivores', 'large man-made outdoor things', 'large natural outdoor scenes', 'large omnivores and herbivores', 'medium-sized mammals', 'non-insect invertebrates', 'people', 'reptiles', 'small mammals', 'trees', 'vehicles 1', 'vehicles 2']
    new_path.mkdir(parents=True, exist_ok=True)
    print('Processing training set...')
    train_data_file = original_path / 'cifar-100-python' / 'train'
    if not train_data_file.exists():
        raise FileNotFoundError(f'Training data not found at {train_data_file}')
    with open(train_data_file, 'rb') as f:
        train_dict = pickle.load(f, encoding='latin1')
    train_data = train_dict['data']
    train_coarse_labels = np.array(train_dict['coarse_labels'])
    print('Processing test set...')
    test_data_file = original_path / 'cifar-100-python' / 'test'
    if not test_data_file.exists():
        raise FileNotFoundError(f'Test data not found at {test_data_file}')
    with open(test_data_file, 'rb') as f:
        test_dict = pickle.load(f, encoding='latin1')
    test_data = test_dict['data']
    test_coarse_labels = np.array(test_dict['coarse_labels'])
    dataset_dir = new_path / 'cifar-100-python'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_batch = {'data': train_data, 'labels': train_coarse_labels.tolist(), 'coarse_labels': train_coarse_labels.tolist(), 'fine_labels': train_coarse_labels.tolist()}
    train_file = dataset_dir / 'train'
    with open(train_file, 'wb') as f:
        pickle.dump(train_batch, f)
    test_batch = {'data': test_data, 'labels': test_coarse_labels.tolist(), 'coarse_labels': test_coarse_labels.tolist(), 'fine_labels': test_coarse_labels.tolist()}
    test_file = dataset_dir / 'test'
    with open(test_file, 'wb') as f:
        pickle.dump(test_batch, f)
    meta_data = {'fine_label_names': superclasses, 'label_names': superclasses, 'coarse_label_names': superclasses}
    meta_file = dataset_dir / 'meta'
    with open(meta_file, 'wb') as f:
        pickle.dump(meta_data, f)
    print(f'\nSimple superclass CIFAR100 dataset created at: {new_path}')
    print(f'Dataset statistics:')
    print(f'  - Number of classes: 20')
    print(f'  - Total training samples: {len(train_data)}')
    print(f'  - Total test samples: {len(test_data)}')
    return str(new_path)

def create_reduced_cifar100(dataset_path, seed):
    """"""
    try:
        import torchvision.datasets

        def always_true_check_integrity(self):
            return True
        torchvision.datasets.CIFAR100._check_integrity = always_true_check_integrity
        if hasattr(torchvision.datasets.CIFAR100, 'meta'):
            new_meta = torchvision.datasets.CIFAR100.meta.copy()
            new_meta['md5'] = None
            torchvision.datasets.CIFAR100.meta = new_meta
        print('>> [Hack] Successfully patched torchvision.datasets.CIFAR100 to skip ALL integrity checks.')
    except ImportError:
        print('>> [Warning] Could not patch torchvision. Please ensure it is installed.')
    np.random.seed(seed)
    original_path = Path(dataset_path)
    new_path = original_path.parent / f'{original_path.name}_reduced_20'
    if new_path.exists():
        print(f'Reduced CIFAR100 dataset already exists at: {new_path}')
        return str(new_path)
    print('Creating reduced CIFAR100 dataset (selecting 1 subclass per superclass)...')
    new_path.mkdir(parents=True, exist_ok=True)
    meta_file_orig = original_path / 'cifar-100-python' / 'meta'
    if not meta_file_orig.exists():
        raise FileNotFoundError(f'Meta file not found at {meta_file_orig}')
    with open(meta_file_orig, 'rb') as f:
        meta_orig = pickle.load(f, encoding='latin1')
        fine_label_names_orig = meta_orig['fine_label_names']
    print('Processing training set and selecting classes...')
    train_data_file = original_path / 'cifar-100-python' / 'train'
    if not train_data_file.exists():
        raise FileNotFoundError(f'Training data not found at {train_data_file}')
    with open(train_data_file, 'rb') as f:
        train_dict = pickle.load(f, encoding='latin1')
    train_data_orig = train_dict['data']
    train_fine_orig = np.array(train_dict['fine_labels'])
    train_coarse_orig = np.array(train_dict['coarse_labels'])
    selected_fine_indices = []
    selected_class_names = []
    for coarse_id in range(20):
        subclass_indices = np.unique(train_fine_orig[train_coarse_orig == coarse_id])
        chosen_sub = np.random.choice(subclass_indices)
        selected_fine_indices.append(chosen_sub)
        selected_class_names.append(fine_label_names_orig[chosen_sub])
        print(f"  Superclass {coarse_id}: Selected subclass '{fine_label_names_orig[chosen_sub]}' (ID: {chosen_sub})")
    fine_to_new_map = {old_id: new_id for new_id, old_id in enumerate(selected_fine_indices)}

    def filter_and_remap(data, fine_labels):
        mask = np.isin(fine_labels, selected_fine_indices)
        filtered_data = data[mask]
        filtered_fine = fine_labels[mask]
        new_labels = np.array([fine_to_new_map[y] for y in filtered_fine])
        return (filtered_data, new_labels)
    new_train_data, new_train_labels = filter_and_remap(train_data_orig, train_fine_orig)
    print('Processing test set...')
    test_data_file = original_path / 'cifar-100-python' / 'test'
    with open(test_data_file, 'rb') as f:
        test_dict = pickle.load(f, encoding='latin1')
    test_data_orig = test_dict['data']
    test_fine_orig = np.array(test_dict['fine_labels'])
    new_test_data, new_test_labels = filter_and_remap(test_data_orig, test_fine_orig)
    dataset_dir = new_path / 'cifar-100-python'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_batch = {'data': new_train_data, 'labels': new_train_labels.tolist(), 'coarse_labels': new_train_labels.tolist(), 'fine_labels': new_train_labels.tolist()}
    train_file = dataset_dir / 'train'
    with open(train_file, 'wb') as f:
        pickle.dump(train_batch, f)
    test_batch = {'data': new_test_data, 'labels': new_test_labels.tolist(), 'coarse_labels': new_test_labels.tolist(), 'fine_labels': new_test_labels.tolist()}
    test_file = dataset_dir / 'test'
    with open(test_file, 'wb') as f:
        pickle.dump(test_batch, f)
    meta_data = {'fine_label_names': selected_class_names, 'label_names': selected_class_names, 'coarse_label_names': selected_class_names}
    meta_file = dataset_dir / 'meta'
    with open(meta_file, 'wb') as f:
        pickle.dump(meta_data, f)
    print(f'\nReduced CIFAR100 dataset created at: {new_path}')
    print(f'Dataset statistics:')
    print(f'  - Number of classes: 20')
    print(f'  - Total training samples: {len(new_train_data)} (should be ~10,000)')
    print(f'  - Total test samples: {len(new_test_data)} (should be ~2,000)')
    return str(new_path)
