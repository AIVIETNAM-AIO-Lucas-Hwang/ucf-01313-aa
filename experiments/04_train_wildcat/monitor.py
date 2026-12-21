"""Read-only GPU and training status, suitable for watch -n 2 -t."""
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "runs/ff_all_1024"
UNIT = "ucf-wildcat-ffall-20261220.service"


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def lines(path):
    if path.exists():
        return path.read_text(errors="replace").splitlines()
    return []


def main():
    events = []
    raw = lines(ROOT / "train.log")
    for line in raw:
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    batches = [e for e in events if e["event"] == "batch"]
    val = [e for e in events if e["event"] == "validation"]
    start = next((e for e in reversed(events) if e["event"] == "start"), {})
    pipeline = lines(ROOT / "pipeline.log")
    active = command("systemctl", "--user", "is-active", UNIT) or "unknown"
    stage = "TEST" if (ROOT / "trained.json").exists() else "TRAIN"
    if pipeline and pipeline[-1].endswith(" complete"):
        stage = "DONE"
    elif active in ("inactive", "failed") or (pipeline and "failed at line" in pipeline[-1]):
        stage = "STOPPED"
    print(f"UCF + WILDCAT   |   {datetime.now():%d/%m/%Y  %H:%M:%S}   |   {stage}   |   service: {active}")
    print("=" * 96)
    gpu = command("nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                  "--format=csv,noheader,nounits").split(", ")
    if len(gpu) == 6:
        name, util, used, total, temp, power = gpu
        print(f"{name}   |   GPU {util}%   |   VRAM {used}/{total} MiB   |   {temp}°C   |   {power} W")
    else:
        print("GPU unavailable")
    print("-" * 96)
    if batches:
        b = batches[-1]
        total = start["batches"]
        fraction = b["batch"] / total
        width = int(fraction * 40)
        print(f"Epoch {b['epoch']}  |  {b['batch']:,} / {total:,} batches  " +
              "[" + "#" * width + "." * (40-width) + f"]  {fraction:.1%}")
        print("FF++ c23   |   6-15 epochs   |   early stopping: 3   |   16 real + 16 fake / batch")
        print("Latest training log:", b["time"], "  |   logged every 250 batches (~72 s)")
        if val:
            print(f"FF++ validation AUC: {val[-1]['auc']:.4%}   |   best: {val[-1]['best']:.4%}")
        else:
            print("FF++ validation AUC: pending until the end of epoch 1")
        same = [item for item in batches if item["epoch"] == b["epoch"]]
        if len(same) >= 2 and stage == "TRAIN" and fraction < 1:
            prev = same[-2]
            seconds = (b["seconds"] - prev["seconds"]) / (b["batch"] - prev["batch"])
            end = datetime.fromisoformat(b["time"]) + timedelta(seconds=(total-b["batch"])*seconds)
            print(f"Speed: {1/seconds:.2f} batches/s   |   Estimated end of epoch (excl. validation): {end:%H:%M:%S}")
        print()
        print("Time       Epoch   Batch    Total loss    Common    Specific    Recon    Contrast    Mask KL")
        for e in batches[-9:]:
            print(f"{e['time'][-8:]}   {e['epoch']:>4}    {e['batch']:>5}    {e['overall']:>10.4f}    " +
                  f"{e['common']:>6.4f}     {e['specific']:>7.4f}   {e['reconstruction']:>6.4f}    " +
                  f"{e['contrastive']:>7.4f}    {e['region']:>7.4f}")
    print("-" * 96)
    for line in pipeline[-3:]:
        print(line[:98])
    if stage == "STOPPED":
        for line in raw[-2:]:
            print(line[:98])
    print()
    print("GPU refresh: 2s   |   Ctrl+C stops the monitor only. Training runs separately.")


if __name__ == "__main__":
    main()
