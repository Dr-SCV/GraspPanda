# Adding a method

The leaderboard and the reproduction tables list published grasping methods with their
reported and their measured results. A method is added with a pull request or requested with
an issue. Authors are welcome to add their own method.

## Listed methods

A method is listed if it has a paper or a preprint, belongs to one of the
[task families](../reproductions/index.md) and has a public implementation.

- The [leaderboard](graspnet1b.md) covers GraspNet-1Billion with the RealSense and the Kinect
  camera and GraspClutter6D. Results on other benchmarks are listed in the reproduction table
  of their task family.
- Each row states its implementation, its weights (`released` or `retrained`) and its
  collision-filter setting.
- A row in the default setting of its table is ranked. A row in another setting is listed
  without a rank and marked ‡.
- The reported value stands next to the measured value. Settings that differ from the paper
  are listed with the method.
- A method without a measured value is listed as `unavailable`, with the public resource
  that is missing.

## Routes

<div class="gp-keys" markdown>

| Case | Route |
|---|---|
| The official implementation is public | Pull request with a folder `reproductions/<family>/<method>/` ([Adding a reproduction](https://github.com/Dr-SCV/GraspPanda/blob/main/CONTRIBUTING.md#adding-a-reproduction)) |
| The method is implemented with the components of the library | Pull request with `configs/<method>/` ([Adding a method to the library](https://github.com/Dr-SCV/GraspPanda/blob/main/CONTRIBUTING.md#adding-a-method-to-the-library)) |
| A request without a script | Issue with the form [Leaderboard submission](https://github.com/Dr-SCV/GraspPanda/issues/new?template=leaderboard_submission.yml) |
| Another result for a listed method, or a correction | Issue with the form [Reproduction result](https://github.com/Dr-SCV/GraspPanda/issues/new?template=reproduction_result.yml) |

</div>

## Content of a submission

1. The paper, the code repository with a pinned commit, and its license.
2. The weights: the URL and the SHA-256 of released weights, or the training command.
3. The command that evaluates the complete test split, and the evaluator it uses.
4. The reported values with their source, for example the table of the paper, and their
   setting: camera, split and collision filter.
5. The measured values, with the GPU model and the date of the run.
6. Each setting that differs from the paper.

[Results format](../reproductions/run.md#results-format) lists the fields of `results.json`
that hold this content.

## Checks

```bash
python -m tools.make_reproduction_pages --validate reproductions/<family>/<method>
pytest tests/unit/test_reproductions.py tests/unit/test_benchmark_pages.py
```

The first command validates the folder of a reproduction. The checks of the pull request run
the tests and build the documentation. A maintainer reviews the pinned commits, the licenses
and the stated settings before the pull request is merged.

## Corrections

An author who finds a setting or a value of their method stated incorrectly opens an issue
with the form
[Reproduction result](https://github.com/Dr-SCV/GraspPanda/issues/new?template=reproduction_result.yml).
The entry is then corrected, or the difference from the paper is added to the entry.
