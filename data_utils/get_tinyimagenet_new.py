import imageio.v2 as imageio
import numpy as np
import os
from collections import defaultdict
from torch.utils.data import Dataset
from PIL import Image
from tqdm.autonotebook import tqdm
from torchvision import transforms
dir_structure_help = '\nTinyImageNetPath\n├── test\n│\xa0\xa0 └── images\n│\xa0\xa0     ├── test_0.JPEG\n│\xa0\xa0     ├── t...\n│       └── ...\n├── train\n│\xa0\xa0 ├── n01443537\n│\xa0\xa0 │\xa0\xa0 ├── images\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 ├── n01443537_0.JPEG\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 ├── n...\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 └── ...\n│\xa0\xa0 │\xa0\xa0 └── n01443537_boxes.txt\n│\xa0\xa0 ├── n01629819\n│\xa0\xa0 │\xa0\xa0 ├── images\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 ├── n01629819_0.JPEG\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 ├── n...\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 └── ...\n│\xa0\xa0 │\xa0\xa0 └── n01629819_boxes.txt\n│\xa0\xa0 ├── n...\n│\xa0\xa0 │\xa0\xa0 ├── images\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 ├── ...\n│\xa0\xa0 │\xa0\xa0 │\xa0\xa0 └── ...\n├── val\n│\xa0\xa0 ├── images\n│\xa0\xa0 │\xa0\xa0 ├── val_0.JPEG\n│\xa0\xa0 │\xa0\xa0 ├── v...\n│\xa0\xa0 │\xa0\xa0 └── ...\n│\xa0\xa0 └── val_annotations.txt\n├── wnids.txt\n└── words.txt\n'

def download_and_unzip(URL, root_dir):
    error_message = 'Download is not yet implemented. Please, go to {URL} urself.'
    raise NotImplementedError(error_message.format(URL))

def _add_channels(img, total_channels=3):
    while len(img.shape) < 3:
        img = np.expand_dims(img, axis=-1)
    while img.shape[-1] < 3:
        img = np.concatenate([img, img[:, :, -1:]], axis=-1)
    return img
'Creates a paths datastructure for the tiny imagenet.\n\nDO NOT INSTANTIATE THIS!\nThis class is protected in order to enable the singleton.\n\nArgs:\n  root_dir: Where the data is located\n  download: Download if the data is not there\n\nMembers:\n  label_id:\n  ids:\n  nit_to_words:\n  data_dict:\n'

class _TinyImageNetPaths(object):

    def __init__(self, root_dir, download=False):
        if download:
            download_and_unzip('http://cs231n.stanford.edu/tiny-imagenet-200.zip', root_dir)
        train_path = os.path.join(root_dir, 'train')
        val_path = os.path.join(root_dir, 'val')
        test_path = os.path.join(root_dir, 'test')
        wnids_path = os.path.join(root_dir, 'wnids.txt')
        words_path = os.path.join(root_dir, 'words.txt')
        self._make_paths(train_path, val_path, test_path, wnids_path, words_path)

    def _make_paths(self, train_path, val_path, test_path, wnids_path, words_path):
        self.ids = []
        with open(wnids_path, 'r') as idf:
            for nid in idf:
                nid = nid.strip()
                self.ids.append(nid)
        self.nid_to_words = defaultdict(list)
        with open(words_path, 'r') as wf:
            for line in wf:
                nid, labels = line.split('\t')
                labels = list(map(lambda x: x.strip(), labels.split(',')))
                self.nid_to_words[nid].extend(labels)
        self.paths = {'train': [], 'val': [], 'test': []}
        self.paths['test'] = list(map(lambda x: os.path.join(test_path, x), os.listdir(test_path)))
        with open(os.path.join(val_path, 'val_annotations.txt')) as valf:
            for line in valf:
                fname, nid, x0, y0, x1, y1 = line.split()
                fname = os.path.join(val_path, 'images', fname)
                bbox = (int(x0), int(y0), int(x1), int(y1))
                label_id = self.ids.index(nid)
                self.paths['val'].append((fname, label_id, nid, bbox))
        train_nids = os.listdir(train_path)
        for nid in train_nids:
            anno_path = os.path.join(train_path, nid, nid + '_boxes.txt')
            imgs_path = os.path.join(train_path, nid, 'images')
            label_id = self.ids.index(nid)
            with open(anno_path, 'r') as annof:
                for line in annof:
                    fname, x0, y0, x1, y1 = line.split()
                    fname = os.path.join(imgs_path, fname)
                    bbox = (int(x0), int(y0), int(x1), int(y1))
                    self.paths['train'].append((fname, label_id, nid, bbox))
'Data structure to hold the data paths to the images.\nOnly used if the images are loaded manually, and not from the pickle.\n\nTODO(z-a-f): Make sure this is not pickled.\n\nArgs:\n  root_dir: Where the data is located\n  download: Download if the data is not there\n\nMembers:\n  label_id:\n  ids:\n  nit_to_words:\n  data_dict:\n'

class TinyImageNetPaths(object):
    instance = None

    def __new__(cls, *args, **kwargs):
        if not TinyImageNetPaths.instance:
            TinyImageNetPaths.instance = _TinyImageNetPaths(*args, **kwargs)
        return TinyImageNetPaths.instance
'Basic data loader.'

class _Loader:

    def __init__(self, tin_dataset, batch_size):
        self.tin = tin_dataset
        if not self.tin.preload:
            raise NotImplementedError('Cannot use batch loader without preloading')
        self.batch_size = batch_size

    def __len__(self):
        batch_num = len(self.tin.images) // self.batch_size
        if self.batch_size * batch_num < len(self.tin.images):
            batch_num += 1
        return batch_num

    def __iter__(self):
        idx = 0
        while idx < len(self.tin):
            if self.batch_size == 1:
                yield self.tin[idx]
            else:
                imgs = self.tin.images[idx:idx + self.batch_size]
                lbls = None if self.tin.mode == 'test' else self.tin.targets[idx:idx + self.batch_size]
                sample = {'image': imgs, 'label': lbls}
                if self.tin.transform and self.tin._train:
                    sample = self.tin.transform(sample)
                yield self.tin.final_transform(sample)
            idx += self.batch_size
'Datastructure for the tiny image dataset.\n\nArgs:\n  root_dir: Root directory for the data\n  mode: One of "train", "test", or "val"\n  preload: Preload into memory\n  load_transform: Transformation to use at the preload time\n  transform: Transformation to use at the retrieval time\n  download: Download the dataset\n  max_samples: Maximum number of samples to get\n\nMembers:\n  tinp: Instance of the TinyImageNetPaths\n  images: Image data\n  targets: Label data\n'

class TinyImageNetDataset(Dataset):

    def __init__(self, root_dir, mode='train', preload=True, load_transform=None, transform=None, download=False, max_samples=None, randomize=False, final_transform=None, selected_classes=None, class_mapping=None):
        """
        selected_classes: list of selected original class indices
        class_mapping: mapping from original class index to new class index
        """
        tinp = TinyImageNetPaths(root_dir, download)
        self.mode = mode
        self.label_idx = 1
        self.preload = preload
        self.transform = transform
        self.final_transform = final_transform
        if self.final_transform is None:
            self.final_transform = lambda x: x
        self.IMAGE_SHAPE = (64, 64, 3)
        self.images = []
        self.targets = []
        self.max_samples = max_samples
        self.samples = tinp.paths[mode]
        self.samples_num = len(self.samples)
        self._train = self.mode != 'test'
        self.selected_classes = selected_classes
        self.class_mapping = class_mapping
        if selected_classes is not None:
            filtered_samples = []
            for s in self.samples:
                label = s[self.label_idx]
                if label in selected_classes:
                    filtered_samples.append(s)
            self.samples = filtered_samples
            self.samples_num = len(self.samples)
            print(f'After filtering: {self.samples_num} samples for {len(selected_classes)} classes in {mode} set')
        if randomize:
            self.samples = np.random.permutation(self.samples)
        if self.max_samples is not None:
            self.samples_num = min(self.max_samples, self.samples_num)
            self.samples = self.samples[:self.samples_num]
        if self.preload:
            load_desc = 'Preloading {} data...'.format(self.mode)
            self.images = [None] * self.samples_num
            self.targets = [None] * self.samples_num
            for idx in tqdm(range(self.samples_num), desc=load_desc):
                s = self.samples[idx]
                img = imageio.imread(s[0])
                img = _add_channels(img)
                img = Image.fromarray(img)
                self.images[idx] = img
                if self.mode != 'test':
                    label = s[self.label_idx]
                    if class_mapping is not None and label in class_mapping:
                        self.targets[idx] = class_mapping[label]
                    else:
                        self.targets[idx] = label
            if load_transform:
                result = load_transform({'image': self.images, 'label': self.targets})
                self.images = result['image']
                self.targets = result['label']

    def __len__(self):
        return self.samples_num

    def __getitem__(self, idx):
        if self.preload:
            img = self.images[idx]
            lbl = None if self.mode == 'test' else self.targets[idx]
        else:
            s = self.samples[idx]
            img = imageio.imread(s[0])
            img = img.transpose(2, 0, 1)
            lbl = None if self.mode == 'test' else s[self.label_idx]
        img = self.transform(img)
        return (img, lbl)
    'Returns an instance of the data loader class that loads batches.'

    def batch_loader(self, batch_size):
        return _Loader(self, batch_size)
    'Sets the dataset to the eval mode -- no transformation will be done.'

    def eval(self):
        self._train = False
    'Sets the dataset to the train mode -- all transformations will be done.'

    def train(self):
        if self.mode == 'test':
            raise RuntimeError('Cannot train on test data')
        self._train = True
    'Sets the data to CUDA mode.'

    def cuda(self):
        self.images = self.images.cuda()
        self.targets = self.targets.cuda()
        return self
    'Sets the data to CPU mode.'

    def cpu(self):
        self.images = self.images.cpu()
        self.targets = self.targets.cpu()
        return self

def select_subset_classes(tinp, seed, num_classes=50):
    """
    Select a subset of classes using a random seed.
    """
    import random
    random.seed(seed)
    all_classes = list(range(len(tinp.ids)))
    selected_classes = random.sample(all_classes, num_classes)
    selected_classes.sort()
    class_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(selected_classes)}
    return (selected_classes, class_mapping)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect a prepared Tiny-ImageNet directory')
    parser.add_argument('--data-root', required=True)
    args = parser.parse_args()
    transform_train = transforms.Compose([transforms.Resize(64), transforms.RandomCrop(64, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    tiny_imagenet_train = TinyImageNetDataset(root_dir=args.data_root, mode='train', transform=transform_train)
    tiny_imagenet_test = TinyImageNetDataset(root_dir=args.data_root, mode='val')
