"""Read only matching Stage1 private client caches; never server window_data."""
import hashlib
import json
import logging
from pathlib import Path


class PrivateProxyCache:
    def __init__(self, directory=None, *, checkpoint=None, dataset, seed, n_clients, ipc):
        self.directory = None
        self.info = None
        self.records = {}
        context = None
        checkpoint_record = None
        if checkpoint:
            checkpoint = Path(checkpoint).resolve()
            for parent in checkpoint.parents:
                marker = parent / 'transfer_manifest.json'
                if marker.is_file():
                    context = json.loads(marker.read_text())
                    relative = checkpoint.relative_to(parent).as_posix()
                    matches = [row for row in context.get('files', [])
                               if row.get('relative') == relative and row.get('kind') == 'global_model']
                    if len(matches) != 1 or matches[0].get('dataset') != dataset:
                        raise ValueError('TAMP checkpoint provenance does not match the dataset/model.')
                    checkpoint_record = matches[0]
                    candidate = parent / 'tamp_private_proxies'
                    if directory is None and (candidate / 'proxy_manifest.json').is_file():
                        directory = candidate
                    break
        if directory is None:
            logging.info('TAMP no matching private Stage1 cache found; true misses use one-time local condensation.')
            return
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f'TAMP private proxy directory: {directory}')
        manifest_file = directory / 'proxy_manifest.json'
        if not manifest_file.is_file():
            manifest_file = directory.parent / 'proxy_manifest.json'
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text())
            if manifest.get('kind') != 'pre-poisoning_private_client_condensation':
                raise ValueError('TAMP cache is not declared as pre-poisoning private client data.')
            info = manifest.get('datasets', {}).get(dataset)
            if info is None or info.get('seed') != seed or info.get('n_clients') != n_clients:
                raise ValueError('TAMP private cache dataset/seed/client partition configuration differs.')
            if manifest.get('ipc') != ipc:
                raise ValueError('TAMP private cache IPC differs.')
            if context is not None:
                if manifest.get('source_run') != context.get('source_run'):
                    raise ValueError('TAMP private cache belongs to another Stage1 run.')
                if info.get('checkpoint_round') != checkpoint_record.get('round'):
                    raise ValueError('TAMP private cache checkpoint boundary differs.')
            selected_directory = manifest_file.parent / dataset
            if directory not in (manifest_file.parent, selected_directory):
                raise ValueError('TAMP explicit cache directory points to a different dataset.')
            directory = selected_directory
            if not directory.is_dir():
                raise FileNotFoundError(f'TAMP dataset private cache: {directory}')
            self.info = info
            for row in manifest.get('files', []):
                if row.get('dataset') == dataset:
                    relative = row['relative']
                    if relative in self.records:
                        raise ValueError('Duplicate TAMP cache manifest entry.')
                    self.records[relative] = row
            logging.info('TAMP private_cache=%s source_run=%s checkpoint_round=%s cached_clients=%s '
                         'missing_clients=%s source_synthesis_iterations=%s', directory,
                         manifest.get('source_run'), info['checkpoint_round'],
                         len(info['selected_rounds']), info['missing_client_ids'],
                         manifest.get('train_syn_epochs'))
        self.directory = directory

    def load(self, client):
        """None means a genuine absence. Partial, corrupt or mismatched data raises."""
        if self.directory is None:
            return None
        cid = str(client._id)
        paths = [self.directory / f'client_{cid}_{suffix}'
                 for suffix in ('images.pt', 'labels.pt', 'meta.pkl')]
        present = [path.is_file() for path in paths]
        if self.info is not None:
            if client._id not in self.info['malicious_ids']:
                raise ValueError(f'TAMP client={cid} is not an owner in the private malicious cache.')
            source_round = self.info['selected_rounds'].get(cid)
            if source_round is None:
                if client._id not in self.info['missing_client_ids'] or any(present):
                    raise ValueError(f'TAMP client={cid} cache presence contradicts its manifest.')
                logging.info('TAMP client=%s true_cache_miss=true; no Stage1 cache at/before checkpoint.', cid)
                return None
            if not all(present):
                raise ValueError(f'TAMP client={cid} declared Stage1 cache is incomplete; not regenerating.')
            for path in paths:
                key = f'{self.directory.name}/{path.name}'
                row = self.records.get(key)
                if (row is None or row.get('client_id') != client._id
                        or row.get('source_round') != source_round
                        or source_round > self.info['checkpoint_round']
                        or path.stat().st_size != row.get('bytes')
                        or hashlib.sha256(path.read_bytes()).hexdigest() != row.get('sha256')):
                    raise ValueError(f'TAMP client={cid} cache identity/hash validation failed: {path.name}')
            logging.info('TAMP client=%s private_cache_source_round=%s', cid, source_round)
        elif not any(present):
            logging.info('TAMP client=%s true_cache_miss=true directory=%s', cid, self.directory)
            return None
        elif not all(present):
            raise ValueError(f'TAMP client={cid} private cache is incomplete; not regenerating.')
        return client.local_data_synthesis_reuse(private_source=self.directory)
