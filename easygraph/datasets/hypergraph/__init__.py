from easygraph._optional import HAS_TORCH as _HAS_TORCH

from .cat_edge_Cooking import *
from .contact_primary_school import *
from .House_Committees import *
from .mathoverflow_answers import *
from .senate_committees import *
from .trivago_clicks import *
from .walmart_trips import *


if _HAS_TORCH:
    from .coauthorship import *
    from .cocitation import *
    from .Yelp import *
