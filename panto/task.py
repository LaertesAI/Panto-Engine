"""A task is a folder with a task.json and a Python module. The engine knows nothing about a task beyond this file.

task.json:
  name        short name, also the folder name of the runs
  module      file name of the task module, next to task.json
  class       class name inside the module (a subclass of panto.tasks.<kind>)
  student     Hugging Face id of the student model
  teacher     Hugging Face id of the teacher model
  teacher_4bit  true: the teacher runs in 4 bit NF4
  data        folder of the data, relative to task.json
  runs        folder of the runs, relative to task.json
  cache       folder for adapters and soft labels (large files), ~ allowed
  test_sets   {name: file in data}; a test set is frozen and never enters data, teach or train
  train_file  file in data with the checked training examples
"""
import importlib.util
import json
import os


class TaskSpec(dict):
    def path(self, key):
        p = os.path.expanduser(self[key])
        return p if os.path.isabs(p) else os.path.join(self["dir"], p)


class Task:
    """Complete base class for custom Panto tasks (Telemach, Utis, etc.)."""

    def __init__(self, spec):
        self.spec = spec

    def teacher_prompt(self, tok, row, think=True):
        return self.prompt(tok, row, think)

    def finished(self, text, think=True):
        return False

    def guard(self, tok, row, think=True):
        return None

    def dedup_key(self, row):
        return str(row.get("request") or row.get("prompt") or row.get("id") or "").strip().lower()

    def aggregate(self, rows, scores):
        n = len(scores)
        ok = sum(1 for s in scores if s.get("call_ok"))
        rate = (ok / n) if n else 0.0
        return {
            "all": {
                "n": n,
                "call_ok": ok,
                "call_ok_rate": rate,
                "name_ok_rate": rate,
                "valid_json_rate": 1.0 if n else 0.0,
            }
        }


def load(task_json):
    task_json = os.path.abspath(task_json)
    if os.path.isdir(task_json):
        task_json = os.path.join(task_json, "task.json")
    spec = TaskSpec(json.load(open(task_json, encoding="utf-8")))
    spec["dir"] = os.path.dirname(task_json)
    spec.setdefault("teacher_4bit", True)
    # A GPU server overrides models without editing task.json: PANTO_STUDENT, PANTO_TEACHER, PANTO_TEACHER_4BIT=0|1
    for env, key in (("PANTO_STUDENT", "student"), ("PANTO_TEACHER", "teacher")):
        if os.environ.get(env):
            spec[key] = os.environ[env]
    if os.environ.get("PANTO_TEACHER_4BIT") in ("0", "1"):
        spec["teacher_4bit"] = os.environ["PANTO_TEACHER_4BIT"] == "1"
    spec.setdefault("runs", "runs")
    spec.setdefault("data", "data")
    spec.setdefault("cache", f"~/.cache/laertes/panto/{spec['name']}")
    for k in ("data", "runs", "cache"):
        os.makedirs(spec.path(k), exist_ok=True)
    mod_path = os.path.join(spec["dir"], spec["module"])
    s = importlib.util.spec_from_file_location(f"panto_task_{spec['name']}", mod_path)
    mod = importlib.util.module_from_spec(s)
    import sys
    sys.path.insert(0, spec["dir"])
    s.loader.exec_module(mod)
    return getattr(mod, spec["class"])(spec)
