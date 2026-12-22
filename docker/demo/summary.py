"""Compare the outputs of the demo with the paper (Sec. IV, Fig. 6) and print the result line."""
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

OUT = Path(os.environ['OUT_DIR'])
PAPER_CS = 10.92
MIN_TRIALS = 9  # the criterion for the genetic algorithm was written for at least 9 trials (the paper did 100)
checks = []


def check(name: str, passed: bool, text: str) -> None:
    """Print and remember one check."""
    checks.append(passed)
    print(f'[demo] {name} {"ok  " if passed else "FAIL"} {text}')


def main() -> int:
    """Return 0 if all checks hold."""
    e = json.loads((OUT / 'exp1.json').read_text())
    check('C1', e['iterator_length'] == e['urdf_models'] == 32768 and e['urdf_ms'] <= 3 * 3.9,
          f"{e['urdf_models']} URDF models in {e['urdf_seconds']:.1f} s, {e['urdf_ms']:.2f} ms each "
          '(paper: 32768, 127 s, 3.9 ms)')
    check('C2', .5 <= e['pin_over_urdf'] <= 2,
          f"direct conversion {e['sample_pin_ms']:.2f} ms, URDF {e['sample_urdf_ms']:.2f} ms, "
          f"ratio {e['pin_over_urdf']:.2f} (paper: equally expensive)")

    for log in sorted(OUT.glob('cs_*.log')):
        text = log.read_text()
        costs = [float(c) for c in re.findall(r'New best cost: ([\d.]+)', text)]
        size = max((int(n) for n in re.findall(r'/(\d+) \[', text)), default=0)
        best = costs[-1] if costs else float('inf')
        seconds = float((OUT / f'{log.stem}.seconds').read_text())
        check('C3', size == 177155 and abs(best / PAPER_CS - 1) <= .02,
              f'{log.stem}: {size} assemblies, best {best:.4f} kg in {seconds / 60:.1f} min '
              '(paper: 177155, 10.92 kg, 5.5 min)')

    trials = [json.loads(p.read_text()) for p in sorted(OUT.glob('ga_*.json'))]
    masses = sorted(t['mass'] for t in trials)
    if masses:
        print('[demo] GA trials [kg]:', ', '.join(f'{m:.3f}' for m in masses))
        text = (f'{len(masses)} GA trials: best {masses[0]:.2f}, median {median(masses):.2f}, '
                f'worst {masses[-1]:.2f} kg, '
                f"{sum(t['seconds'] for t in trials) / len(trials) / 60:.1f} min per trial "
                '(paper, 100 trials: 9.92, 10.92, 13.8 kg, 21.9 min)')
        if len(masses) < MIN_TRIALS:
            print(f'[demo] C4 --   {text}; not judged with fewer than {MIN_TRIALS} trials')
        else:
            check('C4', abs(median(masses) / PAPER_CS - 1) <= .05 and masses[0] < PAPER_CS + .005
                  and masses[-1] <= 13.8, text)
    else:
        check('C4', False, 'no GA trial finished')
    note = '' if len(masses) >= MIN_TRIALS or not masses else ' (C4 not judged)'
    print(f'[demo] RESULT: {"PASS" if all(checks) else "FAIL"}{note}')
    return 0 if all(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
