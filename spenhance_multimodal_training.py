from math import ceil
from torch.utils.data import DataLoader, IterableDataset

class spEnhanceJointBatches(IterableDataset):

    def __init__(self, datasets, batch_size, training):
        self.datasets = datasets
        self.batch_size = batch_size
        self.training = training

    def __len__(self):
        return max((ceil(len(d) / self.batch_size) for d in self.datasets.values()))

    def __iter__(self):
        loaders = {key: DataLoader(dataset, batch_size=self.batch_size, shuffle=self.training) for key, dataset in self.datasets.items()}
        iterators = {key: iter(loader) for key, loader in loaders.items()}
        for _ in range(len(self)):
            batch = {}
            for key, loader in loaders.items():
                try:
                    batch[key] = next(iterators[key])
                except StopIteration:
                    if self.training:
                        iterators[key] = iter(loader)
                        batch[key] = next(iterators[key])
                    else:
                        batch[key] = None
            yield batch

def independent_loaders(dataset, val_dataset, batch_size):
    return (DataLoader(spEnhanceJointBatches(dataset, batch_size, True), batch_size=None), DataLoader(spEnhanceJointBatches(val_dataset, batch_size, False), batch_size=None))
