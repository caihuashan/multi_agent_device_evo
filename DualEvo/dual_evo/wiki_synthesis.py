"""Legacy import alias. The implementation lives in dsh_complex/dsh_memory/wiki_synthesis.py."""
import sys
from dual_evo.dsh_bridge import load_memory

sys.modules[__name__] = load_memory().wiki_synthesis
