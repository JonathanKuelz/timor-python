"""Independent check of a solution: usage verify_solution.py <user_study folder> <module name or ID> ...

Looks for joint angles that reach each goal within its tolerance, inside the joint limits, without any collision, and
with static torques inside the limits. The torque is evaluated at the solution itself (the search code evaluates it at
the start value of the last IK attempt, RobotBase.ik_scipy in timor/Robot.py).
"""
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import common  # noqa: E402  (needs the path above)
from timor import ModuleAssembly, ModulesDB, Task  # noqa: E402

ATTEMPTS = 500


def main() -> None:
    """Print one JSON line with the outcome."""
    np.random.seed(0)
    db = common.prepare_for_user_study(ModulesDB.from_name(common.DB))
    task = Task.Task.from_json_file(common.TASK_FILE, None)
    ids = [db.by_name[m].id if m in db.by_name else m for m in sys.argv[2:]]
    if ids[0] != common.BASE_MODULE:
        ids = [common.BASE_MODULE] + ids + [common.EEF_MODULE]
    assembly = ModuleAssembly.from_serial_modules(db, ids)
    robot = assembly.robot
    goals = {}
    for goal in task.goals:
        found = {'pose_and_collision_free': 0, 'also_torque_ok': 0}
        for _ in range(ATTEMPTS):
            q, reached = robot.ik(goal.goal_pose, q_init=robot.random_configuration(), max_iter=500, max_n_tries=0)
            robot.update_configuration(q)
            if not (reached and robot.q_in_joint_limits(q)) or robot.has_self_collision() or robot.has_collisions(task):
                continue
            found['pose_and_collision_free'] += 1
            load = float(np.max(np.abs(robot.static_torque(q)) / robot.joint_torque_limits))
            found['lowest_torque_ratio'] = min(load, found.get('lowest_torque_ratio', load))
            if load <= 1:
                found['also_torque_ok'] += 1
        goals[goal.id] = found
    valid = all(g['also_torque_ok'] > 0 for g in goals.values())
    print(json.dumps({'modules': ids, 'mass': float(assembly.mass), 'dof': robot.njoints, 'valid': valid,
                      'goals': goals}))


if __name__ == '__main__':
    main()
