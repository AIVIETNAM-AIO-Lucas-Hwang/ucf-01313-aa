"""Record progress and exit status while the detached UCF run is active."""

import argparse
from datetime import datetime
from pathlib import Path
import re
import shutil
import subprocess
import time


def read_tail(path, size=32768):
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - size))
        return file.read().decode(errors="replace")


def report(message, *, notify=False):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)
    if notify and shutil.which("notify-send"):
        subprocess.run(
            ["notify-send", "UCF training", message],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("console", type=Path)
    parser.add_argument("training_log", type=Path)
    args = parser.parse_args()

    last_report = float("-inf")
    old_checkpoint = ""
    stalled = False
    while True:
        trainer_log = args.training_log.read_text()
        tail = read_tail(args.console)
        statuses = re.findall(r"Training process exit code (\d+)", tail)
        if statuses:
            code = int(statuses[-1])
            early_stop = re.findall(r"Early stopping after (\d+) completed epochs", trainer_log)
            if code:
                report(f"Training exited with code {code}. See {args.console.name}.", notify=True)
            elif early_stop:
                report(f"Training finished by early stopping after {early_stop[-1]} epochs.", notify=True)
            else:
                report("Training completed its configured schedule.", notify=True)
            return

        active = subprocess.run(
            ["tmux", "-L", "ucf-reproduction", "has-session", "-t", "ucf"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if not active:
            report(f"The training session ended. See {args.console.name} for the final output.", notify=True)
            return

        checkpoints = [line for line in trainer_log.splitlines() if "Checkpoint saved to " in line]
        if checkpoints and checkpoints[-1] != old_checkpoint:
            old_checkpoint = checkpoints[-1]
            report(old_checkpoint.split(" - INFO - ", 1)[-1])

        now = time.monotonic()
        if now - last_report >= 600:
            epochs = re.findall(r"Epoch\[(\d+)\] start!", trainer_log)
            progress = re.findall(r"(\d+/\d+) \[([^\r\n\]]+)\]", tail)
            in_validation = trainer_log.rfind("Test start!") > trainer_log.rfind("Test Done!")
            phase = "validation" if in_validation else "training"
            detail = f", {progress[-1][0]} [{progress[-1][1]}]" if progress else ""
            epoch = epochs[-1] if epochs else "starting"
            report(f"Epoch {epoch}, {phase}{detail}")
            last_report = now

        quiet = time.time() - args.console.stat().st_mtime
        if quiet > 600 and not stalled:
            report(f"The training log has been quiet for {quiet / 60:.0f} minutes.", notify=True)
            stalled = True
        elif quiet <= 600:
            stalled = False
        time.sleep(30)


if __name__ == "__main__":
    main()
