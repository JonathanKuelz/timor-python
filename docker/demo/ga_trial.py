"""One trial of the paper's genetic algorithm: user_study/ga_solution.py with its default (tuned) settings.

Usage: ga_trial.py <user_study folder> <seed>
"""
import json
import os
from pathlib import Path
import random
import sys
from time import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import ga_solution  # noqa: E402  (needs the path above)


def main() -> None:
    """Run the trial and write ga_<seed>.json."""
    seed = int(sys.argv[2])
    out = Path(os.environ['OUT_DIR'])
    random.seed(seed)
    np.random.seed(seed)
    # Only the output locations of the authors' script are changed
    ga_solution.GA_FILE = out / f'ga_{seed}.log'
    ga_solution.HISTORY = out / f'ga_{seed}_history'
    ga_solution.HISTORY.mkdir(exist_ok=True)
    t0 = time()
    mass = ga_solution.main()
    result = {'seed': seed, 'mass': float(mass), 'seconds': time() - t0}
    print(json.dumps(result))
    (out / f'ga_{seed}.json').write_text(json.dumps(result))


if __name__ == '__main__':
    main()
