from easygraph._optional import optional_torch_modules as _torch_imports

from .dhcf import DHCF
from .hgnn import HGNN
from .hgnnp import HGNNP
from .hnhn import HNHN
from .hwnn import HWNN
from .hypergcn import HyperGCN
from .unignn import UniGAT
from .unignn import UniGCN
from .unignn import UniGIN
from .unignn import UniSAGE


with _torch_imports():
    from .setgnn import SetGNN
