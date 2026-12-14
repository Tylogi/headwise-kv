"""Calculate mean binary reward from a complete tau2-bench result file."""

import argparse
import csv
import json
import sys
from pathlib import Path


def score(data):
    n = data["info"]["num_trials"]
    tasks = [str(t["id"]) for t in data["tasks"]]
    if n <= 0 or not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("expected unique tasks and a positive trial count")
    expected = {(task, trial) for task in tasks for trial in range(n)}
    successes = 0
    for sim in data["simulations"]:
        key = (str(sim["task_id"]), sim["trial"])
        if key not in expected:
            raise ValueError(f"unexpected or repeated trial {key}")
        expected.remove(key)
        reward = (sim["reward_info"] or {}).get("reward")
        if reward not in (0, 1):
            raise ValueError(f"expected binary reward at {key}")
        successes += int(reward)
    if expected:
        raise ValueError(f"missing {len(expected)} task-trial pairs")
    episodes = n * len(tasks)
    return len(tasks), n, episodes, successes, 100 * successes / episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "domain", "tasks", "trials", "episodes", "successes", "percent"])
    for path in args.files:
        with path.open() as f:
            writer.writerow([path.parent.name, path.stem, *score(json.load(f))])


if __name__ == "__main__":
    main()
