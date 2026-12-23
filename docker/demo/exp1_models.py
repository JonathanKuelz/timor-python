"""Experiment 1 of the paper: URDF models for all assemblies of the IMPROV module set.

Runs the code cells of the authors' notebook tutorials/experiment_one.ipynb unchanged. Then converts the same
assemblies directly to Pinocchio, and compares both kinds of model on a sample of assemblies.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from time import time

import numpy as np
import pinocchio as pin

PIN_SAMPLE = int(os.environ.get('PIN_SAMPLE', '4096'))  # assemblies for the direct conversion
CHECK_SAMPLE = 50  # assemblies for the comparison of the two models


def run_notebook(notebook: Path) -> dict:
    """Run all code cells in one script and return its variables."""
    cells = json.loads(notebook.read_text())['cells']
    code = '\n\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code')
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / 'experiment_one.py'
        script.write_text(code)
        return runpy.run_path(str(script))


def compare_models(assembly, rng: np.random.Generator) -> tuple:
    """Largest difference in end-effector pose and joint torques: URDF read by Pinocchio against the direct model."""
    direct = assembly.to_pin_robot()
    with tempfile.TemporaryDirectory() as tmp:
        urdf = Path(tmp) / 'robot.urdf'
        urdf.write_text(assembly.to_urdf())
        model = pin.buildModelFromUrdf(str(urdf))
    data, data_direct = model.createData(), direct.model.createData()
    q, dq, ddq = (rng.uniform(-1.5, 1.5, model.nq) for _ in range(3))
    pin.framesForwardKinematics(model, data, q)
    pin.framesForwardKinematics(direct.model, data_direct, q)
    pose = np.abs(data.oMf[model.nframes - 1].homogeneous
                  - data_direct.oMf[direct.model.nframes - 1].homogeneous).max()
    tau = pin.rnea(model, data, q, dq, ddq)
    tau_direct = pin.rnea(direct.model, data_direct, q, dq, ddq)
    return pose, np.abs(tau - tau_direct).max() / max(1., np.abs(tau).max())


def main() -> None:
    """Run the experiment and write exp1.json."""
    out = run_notebook(Path(sys.argv[1]))
    iterator = out['improv_iter']
    result = {'iterator_length': len(iterator), 'urdf_models': out['i'] + 1, 'urdf_seconds': out['delta_t'],
              'urdf_ms': 1000 * out['delta_t'] / (out['i'] + 1)}

    step = max(1, len(iterator) // PIN_SAMPLE)
    iterator.reset()
    # reset() leaves these behind; the authors' notebook sets them in the same way
    iterator._current_joint_combination = iterator.joint_combinations[iterator.state.joints]
    iterator._current_num_joint_combinations = len(iterator.valid_joint_combinations)
    iterator._current_num_joint_modules = len(iterator.joint_combinations[iterator.state.joints])
    sample = [a for i, a in enumerate(iterator) if i % step == 0]
    # Fresh, alternating timings of both conversions on the same assemblies
    t_urdf = t_pin = 0.
    for assembly in sample:
        t0 = time()
        assembly.to_urdf()
        t1 = time()
        assembly.to_pin_robot()
        t2 = time()
        t_urdf += t1 - t0
        t_pin += t2 - t1
    result.update(sample=len(sample), sample_urdf_ms=1000 * t_urdf / len(sample),
                  sample_pin_ms=1000 * t_pin / len(sample), pin_over_urdf=t_pin / t_urdf)

    rng = np.random.default_rng(0)
    diffs = [compare_models(sample[i], rng) for i in rng.choice(len(sample), CHECK_SAMPLE, replace=False)]
    result.update(max_pose_difference=float(max(d[0] for d in diffs)),
                  max_relative_torque_difference=float(max(d[1] for d in diffs)))
    print(json.dumps(result, indent=2))
    Path(os.environ['OUT_DIR'], 'exp1.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
