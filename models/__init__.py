from .autobot.autobot import AutoBotEgo
from .wayformer.wayformer import Wayformer
from .g2ltraj.g2ltraj import G2LTraj
from .causalode.causalode import CausalODE
from .mtr.MTR import MotionTransformer
from .ape.MTRwithRanking import MotionTransformerWithRanking
from .ODEWayformer.odewayformer import ODEWayformer
from .DODEFormer.Dodeformer import Dodeformer

__all__ = {
    'autobot': AutoBotEgo,
    'wayformer': Wayformer,
    'G2LTraj': G2LTraj,
    'causalode': CausalODE,
    'MTR': MotionTransformer,
    'APE': MotionTransformerWithRanking,
    'ODEWayformer' : ODEWayformer,
    'DODEFormer': Dodeformer,
}


def build_model(config):
    model = __all__[config.method.model_name](
        config=config
    )

    return model
