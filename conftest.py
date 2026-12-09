"""Make the project packages importable when running ``pytest`` from a source
checkout without an editable install."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
