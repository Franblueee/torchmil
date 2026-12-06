"""Locked, recoverable launch dashboards; durable state lives in ignored output/."""

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


COLUMNS = [
    "Launch ID", "Experiment / launcher", "State", "Completed tasks", "Total tasks",
    "Running tasks", "Failed tasks", "Remaining tasks", "Configurations / summary",
    "Started", "Last updated", "Notes / logs",
]
FILES = ("running.md", "completed.md", "failed.md")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def process_token(pid):
    try:
        # starttime disambiguates reused PIDs; zombies are no longer executing.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


def atomic_write(path, text):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ExperimentStatus:
    def __init__(self, root):
        self.root = Path(root)
        self.dashboard = self.root / "running_experiments"
        self.state_dir = self.root / "output" / "experiment_status"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.dashboard / "logs").mkdir(parents=True, exist_ok=True)

    @contextmanager
    def locked(self):
        with (self.state_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def load(self, launch_id):
        return json.loads((self.state_dir / f"{launch_id}.json").read_text())

    def save(self, launch):
        atomic_write(self.state_dir / f"{launch['id']}.json", json.dumps(launch, indent=2))

    def render(self):
        # JSON is the journal. Re-rendering repairs interruption between dashboard replacements.
        launches = [json.loads(p.read_text()) for p in self.state_dir.glob("*.json")]
        known_ids = {launch["id"] for launch in launches}
        tables = {name: [] for name in FILES}
        for name in FILES:
            path = self.dashboard / name
            if path.exists():
                for line in path.read_text().splitlines():
                    cells = [part.strip() for part in line.strip().strip("|").split("|")]
                    if line.startswith("|") and cells[0] not in known_ids | {"Launch ID", "---"}:
                        tables[name].append(line)
        for launch in launches:
            active = launch["state"] in ("Pending", "Running")
            owner_alive = process_token(launch["pid"]) == launch["token"]
            children_alive = any(
                task.get("state") == "Running" and task.get("pid") and task.get("token") is not None
                and process_token(task["pid"]) == task["token"]
                for task in launch["tasks"].values()
            )
            if active and not owner_alive and not children_alive:
                launch["state"] = "Interrupted"
                launch["updated"] = now()
                launch["notes"] += "; launcher disappeared; recovered on next tracker invocation"
                for task in launch["tasks"].values():
                    if task["state"] == "Running":
                        task["state"] = "Interrupted"
                self.save(launch)
                active = False
            counts = {state: sum(t["state"] == state for t in launch["tasks"].values())
                      for state in ("Completed", "Running", "Failed", "Interrupted")}
            total = len(launch["tasks"])
            notes = launch["notes"]
            if active:
                notes += f"; running_experiments/logs/{launch['id']}.txt"
            values = [launch["id"], launch["name"], launch["state"], counts["Completed"],
                      total, counts["Running"], counts["Failed"] + counts["Interrupted"],
                      total - counts["Completed"], launch["summary"], launch["started"],
                      launch["updated"], notes]
            row = "| " + " | ".join(str(v).replace("|", "&#124;").replace("\n", " ") for v in values) + " |"
            destination = "running.md" if active else "completed.md" if launch["state"] == "Completed" else "failed.md"
            tables[destination].append(row)
        header = "| " + " | ".join(COLUMNS) + " |\n"
        header += "| " + " | ".join("---:" if 3 <= i <= 7 else "---" for i in range(len(COLUMNS))) + " |\n"
        for name, rows in tables.items():
            atomic_write(self.dashboard / name, header + "\n".join(rows) + ("\n" if rows else ""))
        # Remove overview logs only after the terminal row has been persisted.
        for launch in launches:
            if launch["state"] not in ("Pending", "Running"):
                (self.dashboard / "logs" / f"{launch['id']}.txt").unlink(missing_ok=True)

    def create(self, name, task_ids, summary, notes):
        launch_id = name + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        launch = dict(id=launch_id, name=name, state="Pending", tasks={key: {"state": "Pending"} for key in task_ids},
                      summary=summary, notes=notes, started=now(), updated=now(), pid=os.getpid(), token=process_token(os.getpid()))
        with self.locked():
            self.save(launch)
            self.event(launch_id, "Launch initialized")
            self.render()
        return launch_id

    def event(self, launch_id, message):
        with (self.dashboard / "logs" / f"{launch_id}.txt").open("a") as handle:
            handle.write(f"{now()} {message}\n")

    def task(self, launch_id, task_id, state, pid=None, note=""):
        with self.locked():
            launch = self.load(launch_id)
            launch["tasks"][task_id] = dict(state=state, pid=pid, token=process_token(pid) if pid else None)
            launch["state"] = "Running"
            launch["updated"] = now()
            if note:
                launch["notes"] += f"; {task_id}: {note}"
            self.save(launch)
            self.event(launch_id, f"{task_id}: {state} {note}")
            self.render()

    def finish(self, launch_id, interrupted=False, note=""):
        with self.locked():
            launch = self.load(launch_id)
            tasks = launch["tasks"].values()
            if interrupted:
                for task in tasks:
                    if task["state"] == "Running":
                        task["state"] = "Interrupted"
            succeeded = sum(task["state"] == "Completed" for task in tasks)
            launch["state"] = ("Interrupted" if interrupted else "Completed" if succeeded == len(launch["tasks"])
                               else "Partial" if succeeded else "Failed")
            launch["updated"] = now()
            launch["notes"] += "; " + note if note else ""
            self.save(launch)
            self.render()
