"""Legacy DeepKAN import; use `smilekan.experiments.nested_comp`."""
from .experiments.nested_comp import *
from .experiments.nested_comp import NestedComp, NestedCompConfig

DeepKAN = NestedComp
DeepConfig = NestedCompConfig
