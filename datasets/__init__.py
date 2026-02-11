from .autobot_dataset import AutoBotDataset
from .wayformer_dataset import WayformerDataset
from .g2ltraj_dataset import G2LTrajtDataset
from .causalode_dataset import CausalODEDataset
from .mtr_dataset import MTRDataset
from.ape_dataset import APEDataset
from .odewayformer_dataset import ODEWayformerDataset
from .dodeformer_dataset import DODEformerDataset

__all__ = {
    'autobot': AutoBotDataset,
    'wayformer': WayformerDataset,
    'G2LTraj': G2LTrajtDataset,
    'causalode': CausalODEDataset,
    'MTR': MTRDataset,
    'APE': APEDataset,
    'ODEWayformer': ODEWayformerDataset,
    'DODEFormer' : DODEformerDataset,
}


def build_dataset(config, val=False, missing=False):
    dataset = __all__[config.method.model_name](
        config=config, is_validation=val, missing_data=missing
    )
    return dataset
