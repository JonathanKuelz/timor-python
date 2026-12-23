---
venue: IROS
year: 2023
repo: tum-cps__timor-python
url: https://gitlab.lrz.de/tum-cps/timor-python
commit: daff0c6
paper: "Timor Python: A Toolbox for Industrial Modular Robotics"
languages: Python, C++ (one extension)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/ (run_demo.bash, exp1_models.py, ga_trial.py, verify_solution.py, summary.py, fetch_cobra.py)
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled IMPROV module set and user-study task; downloaded RobCo module set modrob-gen2 from the public CoBRA server (18.5 MB, 78 MB with two sets timor also fetches)
demo: both experiments of the paper with the authors' scripts at their tag IROS_user_study - URDF models for 32,768 assemblies, constrained search over 177,155 assemblies, genetic algorithm with 500 generations
run_command: docker build -t osrr/tum-cps__timor-python:demo . && docker run --rm osrr/tum-cps__timor-python:demo
result: partial
result_detail: "32,768 IMPROV assemblies exported to URDF at 5.4 ms each (paper 32,768, 3.9 ms); constrained search over 177,155 assemblies 10.92, 10.99 and 10.92 kg in 3 runs (paper 10.92); 18 GA trials instead of 100 (two sets of 9): best 9.93, median 10.95, worst 11.81 kg (paper 9.92, 10.92, 13.8); direct Pinocchio conversion 1.96x, 2.08x and 2.08x the URDF time in 3 runs, over the 2x limit twice (paper: equal)"
fixes: paper's code taken from the authors' GitHub mirror because gitlab.lrz.de now asks for a login; one-line upstream iterator fix applied to the tagged commit (experiment 1 crashes without it); Pinocchio 2.6.19 because the March 2023 wheels need cmeel-boost 1.81, no longer on PyPI; JSON schemata answer HTTP 401, replaced by schemata that accept everything for the paper's version
image_size: 3.13 GB
build_minutes: 3
work_minutes: 160
date: "2026-12-22"
---

## Summary

The table shows the first runs. The "Later runs" below add one run of the default command and nine more trials of the genetic algorithm.

Timor assembles robot modules into kinematic, dynamic and collision models and searches for the best assembly for a task. The main numbers of both experiments are reproduced; one minor claim, equal cost of the two model conversions, is not. Both were run with the authors' own scripts and data, on the same CPU model as the paper (i7-11700KF), limited to 3 CPUs and shared with other jobs.

| Quantity (paper Sec. IV, Fig. 6) | Paper | Here |
| --- | --- | --- |
| Six-joint assemblies of the IMPROV set | 32,768 | 32,768 |
| URDF for all of them | 127 s, 3.9 ms each | 177 s, 5.4 ms each (both of 2 runs) |
| Direct conversion to Pinocchio | "equally computationally expensive" | 1.96x and 2.08x the URDF time (6.8 vs 3.5 ms, 7.8 vs 3.7 ms) |
| Constrained search: assemblies | 177,155 | 177,155 |
| Constrained search: best mass | 10.92 kg | 10.92 and 10.99 kg (2 runs) |
| Constrained search: run time | 5.5 min | 9.4 and 9.5 min (2 runs in parallel) |
| Genetic algorithm: best | 9.92 kg (100 trials) | 9.93 kg (9 trials) |
| Genetic algorithm: median | 10.92 kg | 11.28 kg |
| Genetic algorithm: worst | 13.8 kg | 11.81 kg |
| Genetic algorithm: time per trial | 21.9 min | 26.3 min (3 in parallel) |
| Human experts: best, median | 11.13, 14.1 kg | not repeated (needs people) |

The best robot found here has three joints and two L-shaped links, as the paper describes its best one (Fig. 4). Its exact mass is 9.9287 kg; the paper prints 9.92.

## Repository

- `tutorials/experiment_one.ipynb`: experiment 1. The notebook stored at the tagged commit still contains the authors' output, 126.95 s and 3.87 ms per model, which is the paper's number.
- Experiment 2 is no longer on the main branch. `user_study/README.md` points to commit `c15ec61` (tag `IROS_user_study`), with `brute_force_solution.py` (constrained search) and `ga_solution.py` (genetic algorithm).
- `gitlab.lrz.de/tum-cps/timor-python` now redirects to a login page. The authors' mirror `github.com/JonathanKuelz/timor-python` is public and has the tag. The GitLab issues could not be read. Issues are disabled on the mirror; its only pull request, by the first author and closed, is about the outage of the CoBRA schemata (HTTP 401), and the fix is in the current version.
- The mirror has Git LFS disabled, and one file is stored with LFS (`tests/data/sample_tasks/assets/IWB Hermle UWF 900_only.ply`). Where git-lfs is installed, a plain `git clone` stops at that file; `GIT_LFS_SKIP_SMUDGE=1 git clone ...` works. The demo and the selected tests do not need the file.

## Pass criterion (written 2026-12-22 before the first run, unchanged)

Source: Sec. IV and Fig. 6 of the paper (arXiv 2209.06758v2). Code: the authors' commit `c15ec61`.

- **C1 model generation (Sec. IV-A):** the authors' notebook `experiment_one.ipynb` yields exactly 32,768 assemblies, all exported to URDF without error, at no more than 3x the paper's 3.9 ms per model.
- **C2 direct conversion (Sec. IV-A, "equally computationally expensive"):** time per model for assembly -> Pinocchio within 0.5x to 2x of the time for assembly -> URDF, same assemblies.
- **C3 constrained search (Sec. IV-B):** search space of exactly 177,155 assemblies; in each of 2 runs the best mass is within 2 % of 10.92 kg.
- **C4 genetic algorithm (Sec. IV-B, Fig. 6):** at least 9 trials with the authors' full settings (population 50, 500 generations; the paper did 100 trials): median within 5 % of 10.92 kg, best no heavier than 10.92 kg, worst no heavier than 13.8 kg.

PASS = C1 to C4 all hold. Run times of C3 and C4 are reported but not judged, because the host is shared.

## Steps

1. Read the paper (text and page images of Sec. IV and Fig. 6) and wrote the criterion.
2. Built one image with two environments: the tagged commit with package versions of March 2023 (`uv --exclude-newer 2023-03-14`), and this checkout.
3. `ImportError: libboost_python310.so.1.81.0`: the Pinocchio wheels of early 2023 are linked to cmeel-boost 1.81, which PyPI no longer has (only 1.80 and 1.82 from that time). Used pin 2.6.19, hpp-fcl 2.3.4, eigenpy 3.1.0 and cmeel-boost 1.82 (June 2023).
4. Experiment 1 stopped at the tagged commit: `LiuIterator.py, line 132: TypeError: tuple indices must be integers or slices, not tuple`. The iterator lists joint combinations from `min_dof` modules on, but the IMPROV joint modules have two joints each, so with `min_dof=6` nothing is left. Applied the line of the current version, `range(0, self.max_dof + 1)`. The constrained search uses modules with one joint, so its search space is unaffected.
5. The CoBRA server gives the module sets, but the JSON schemata answer HTTP 401 (the authors describe this as an outage in their commit 78ac2ea). For the paper's version, schemata that accept everything are used instead; the current version of timor skips the validation in that case too (`timor/utilities/schema.py`). Only the validation of the input files is lost.
6. Ran experiment 1, two constrained searches in parallel, and nine genetic-algorithm trials (seeds 1 to 9, three at a time) with the authors' default settings.
7. Checked the best robots with a separate script (`verify_solution.py`): goal pose, joint limits, collisions, and static torques at the solution. All three (9.93, 10.92, 10.99 kg) are valid; at the least loaded configuration found for each goal, the joint torques are at most 46 % of the limit.
8. Test suite of the current version (`tests`, the selection of the authors' CI): 154 passed, 1 skipped. A first run had 18 failures, all from this image: one test deletes the schemata and downloads them again (HTTP 401), and timor had already registered the placeholder files. The placeholders are now written only for the paper's version.

## Result

```
[demo] C1 ok   32768 URDF models in 176.6 s, 5.39 ms each (paper: 32768, 127 s, 3.9 ms)
[demo] C2 ok   direct conversion 6.84 ms, URDF 3.50 ms, ratio 1.96 (paper: equally expensive)
[demo] C3 ok   cs_1: 177155 assemblies, best 10.9932 kg in 9.5 min (paper: 177155, 10.92 kg, 5.5 min)
[demo] C3 ok   cs_2: 177155 assemblies, best 10.9237 kg in 9.4 min (paper: 177155, 10.92 kg, 5.5 min)
[demo] GA trials [kg]: 9.929, 10.924, 10.970, 10.993, 11.276, 11.435, 11.436, 11.806, 11.806
[demo] C4 ok   9 GA trials: best 9.93, median 11.28, worst 11.81 kg, 26.3 min per trial (paper, 100 trials: 9.92, 10.92, 13.8 kg, 21.9 min)
[demo] RESULT: PASS
```

**Second run of experiment 1: C2 fails.** 32,768 models in 176.9 s (5.40 ms each), direct conversion 7.75 ms against 3.73 ms for the URDF, ratio 2.08, above the limit of 2. The criterion was not changed. C1, C3 and C4 hold in every run; C2 holds in one of two. The PASS above belongs to the first run only; for this reason, and because of the reduced number of trials, the result is `partial`.

The URDF models and the direct models agree: on 50 random assemblies the largest difference is 1.6e-14 in the end-effector pose and 1.6e-14 (relative) in the joint torques.

## Later runs (2026-12-22, evening)

The image was built again from the branch of the pull request, which starts at the same commit, and the default command was run in one go (38 minutes):

```
[demo] C1 ok   32768 URDF models in 181.9 s, 5.55 ms each (paper: 32768, 127 s, 3.9 ms)
[demo] C2 FAIL direct conversion 7.58 ms, URDF 3.65 ms, ratio 2.08 (paper: equally expensive)
[demo] C3 ok   cs_1: 177155 assemblies, best 10.9237 kg in 9.1 min (paper: 177155, 10.92 kg, 5.5 min)
[demo] GA trials [kg]: 9.929, 9.929, 9.929
[demo] C4 --   3 GA trials: best 9.93, median 9.93, worst 9.93 kg, 22.4 min per trial (paper, 100 trials: 9.92, 10.92, 13.8 kg, 21.9 min); not judged with fewer than 9 trials
[demo] RESULT: FAIL (C4 not judged)
```

- **C2** has now failed in two of three runs, so the default command can end with `FAIL` and exit code 1 for this reason alone.
- **C4** was written for at least 9 trials. `summary.py` now reports it without judging it when there are fewer; the criterion itself is unchanged.
- **Six more trials** (seeds 4 to 9) gave 11.389, 10.993, 10.924, 10.924, 10.924 and 10.186 kg. This second set of nine has best 9.93, median 10.92, worst 11.39 kg; C4 holds. All 18 trials together: best 9.93, median 10.95, worst 11.81 kg.
- **A seed does not repeat a trial:** seeds 1 to 3 gave 11.44, 11.28 and 11.81 kg in the first set and 9.93 kg each here. The start values of the inverse kinematics come from Pinocchio's own random generator, which the Python and NumPy seeds do not set.
- **Test suite:** 153 passed, 1 failed, 1 skipped. `test_get_schema` sends requests to the CoBRA server until it refuses, and this time the server closed the connection, which the test does not catch. In the earlier run the same suite gave 154 passed, 1 skipped.

## How to reproduce

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/tum-cps__timor-python.git
cd tum-cps__timor-python
docker build -t osrr/tum-cps__timor-python:demo .
docker run --rm osrr/tum-cps__timor-python:demo                   # one search, 3 GA trials
mkdir -p out && chmod a+w out                                     # the runs of this log
docker run --rm -e CS_RUNS=2 -e GA_TRIALS=9 -v "$PWD/out:/out" osrr/tum-cps__timor-python:demo
docker run --rm osrr/tum-cps__timor-python:demo tests             # test suite of the current version
```

## Limitations / notes

- 18 genetic-algorithm trials instead of 100. The first nine had a median of 11.28 kg, 3.3 % above the paper's; the second nine had 10.92 kg, so the first difference was within the spread between sets.
- Direct conversion to Pinocchio took about twice as long as the URDF export here, not the same. Limit of the criterion 2x: met once (1.96), missed twice (2.08, 2.08). Is this due to the newer Pinocchio wheels? Not confirmed.
- The user study with eight experts was not repeated.
- The stages of the runs above were run one after the other in separate containers, and the summary was computed from their outputs. The image was then rebuilt with the same scripts (only the placeholder schemata of the current version changed); experiment 1 was repeated on the rebuild before that change.
- The default command, which chains the same stages, was run in one go later (see "Later runs").
- The searches are random (start values of the inverse kinematics), so the constrained search does not always find the 10.92 kg robot.
- The paper gives a position tolerance of 0.01 mm; `user_study_task.json` has 1 mm per axis.
- In `RobotBase.ik_scipy` (`timor/Robot.py`, tagged commit) the torque check uses `q`, the start value of the attempt, instead of the solution `sol.x`, and a self-collision rejects a solution only when `ignore_self_collision` is true. Neither made the best robots invalid here (step 7). This concerns the tagged commit only: `ik_scipy` was rewritten later, and the current version has neither line.
- All builds and runs used at most 3 CPUs.

## Reviewer note (2026-12-22)

Written before the later runs.

- The summary and the second run of experiment 1 agree with their raw logs. The criterion (12:29) is older than the first run (12:45).
- `partial` is right although the first run printed PASS: the check on the direct conversion failed in the repeat, and 9 of the paper's 100 trials of the genetic algorithm were run. The counts of assemblies (32,768 and 177,155), the best mass of the constrained search (10.92 kg) and the best mass of the genetic algorithm (9.93 against 9.92 kg) agree with the paper.
- The paper's version comes from the public GitHub repository of the first author, `JonathanKuelz/timor-python`, because the GitLab server now asks for a login.
- The check output for the 10.92 and 10.99 kg robots was printed but not saved.
