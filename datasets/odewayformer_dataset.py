from .base_dataset import BaseDataset


class ODEWayformerDataset(BaseDataset):

    def __init__(self, config=None, is_validation=False, missing_data=False):
        super().__init__(config, is_validation, missing_data)
