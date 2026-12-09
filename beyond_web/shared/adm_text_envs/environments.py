"""Native benchmark adapters. Never expose hidden goals/plans in Observation."""
from adm_text_envs.config import load_config
import hashlib
import json
import os
import random
import re
from pathlib import Path

import requests
import yaml

from .core import Observation, json_hash


def reserved_for_pilot(group):
    return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10 == 0


def webshop_task_manifest(goals, split):
    indices = {'test': range(500), 'dev': range(500, 1500),
               'pilot': range(1500, len(goals)), 'train': range(1500, len(goals))}[split]
    records = []
    for i in indices:
        group = f"webshop/product/{goals[i]['asin']}"
        if split in ('train', 'pilot') and reserved_for_pilot(group) != (split == 'pilot'):
            continue
        records.append({'task_id': f'webshop/{i}', 'index': i, 'split': split, 'group_id': group})
    if split in ('train', 'pilot'):
        random.Random(42).shuffle(records)
    return records


def alf_config(root, max_steps):
    cfg = load_config((root / "vendor/alfworld/configs/eval_config.yaml").read_text())
    # dqn here only disables the *expert wrapper*. No DQN policy is used.
    cfg["general"]["training_method"] = "dqn"
    cfg["rl"]["training"]["max_nb_steps_per_episode"] = max_steps
    cfg["env"]["domain_randomization"] = False
    cfg["controller"]["type"] = "mrcnn_astar"
    return cfg


def alf_task_manifest(root, benchmark, split, seed=42):
    from alfworld.agents.environment import get_environment
    mode = {"train": "train", "pilot": "train", "valid_seen": "eval_in_distribution",
            "valid_unseen": "eval_out_of_distribution"}[split]
    kind = "AlfredTWEnv" if benchmark == "alfworld_text" else "AlfredThorEnv"
    cfg = alf_config(root, 50)
    env = get_environment(kind)(cfg, train_eval=mode)
    paths = env.game_files if benchmark == "alfworld_text" else env.json_file_list
    data_root = Path(os.environ["ALFWORLD_DATA"])
    records = []
    for p in sorted(paths):
        p = Path(p)
        traj = json.loads((p.parent / "traj_data.json").read_text())
        # Episode/task group includes all language variants and candidate draws.
        rel = p.parent.relative_to(data_root).as_posix()
        group = rel.split("/trial", 1)[0]
        reserved = reserved_for_pilot(group)
        if split == "train" and reserved:
            continue
        if split == "pilot" and not reserved:
            continue
        records.append({"task_id": rel, "path": str(p), "task_type": traj["task_type"],
                        "split": split, "group_id": group})
    # Interleave deterministically shuffled task types, keeping pilot representative.
    rng = random.Random(seed)
    groups = {}
    for row in records:
        groups.setdefault(row["task_type"], []).append(row)
    for rows in groups.values():
        rng.shuffle(rows)
    result = []
    while any(groups.values()):
        for name in sorted(groups):
            if groups[name]:
                result.append(groups[name].pop())
    return result


class ALFWorldText:
    def __init__(self, root, storage, max_steps):
        self.root, self.storage, self.max_steps = root, storage, max_steps
        self.env = None
        self.task = ""

    def reset(self, record, seed):
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
        # Bypass enumeration only; the official wrappers and game runtime are unchanged.
        self.close()
        wrapper = AlfredTWEnv.__new__(AlfredTWEnv)
        wrapper.config = alf_config(self.root, self.max_steps)
        wrapper.train_eval = "eval_out_of_distribution"
        wrapper.game_files, wrapper.num_games = [record["path"]], 1
        self.env = wrapper.init_env(batch_size=1)
        self.env.seed(seed)
        obs, info = self.env.reset()
        self.info = info
        match = re.search(r"Your task is to:\s*(.+)", obs[0])
        self.task = match[1].strip() if match else obs[0]
        return Observation(self.task, obs[0])

    def step(self, action):
        invalid = action not in self.info.get("admissible_commands", [[]])[0]
        obs, rewards, dones, self.info = self.env.step([action])
        won = bool(self.info["won"][0])
        return Observation(self.task, obs[0]), float(won), bool(dones[0]), {"success": won, "invalid": invalid}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class WebShop:
    def __init__(self, root, storage, max_steps):
        import web_agent_site.utils as utils
        # The official README instructs switching these paths for the full catalog.
        data = storage / "data/webshop"
        utils.DEFAULT_FILE_PATH = str(data / "items_shuffle.json")
        utils.DEFAULT_ATTR_PATH = str(data / "items_ins_v2.json")
        utils.HUMAN_ATTR_PATH = str(data / "items_human_ins.json")
        from web_agent_site.envs import WebAgentTextEnv
        # A single frozen seed fixes product prices, goals, and their shuffle.
        random.seed(233)
        self.env = WebAgentTextEnv(observation_mode="text_rich", file_path=utils.DEFAULT_FILE_PATH,
                                  num_products=None, human_goals=True, get_image=False, show_attrs=False)
        self.storage, self.max_steps = storage, max_steps

    def manifest(self, split):
        return webshop_task_manifest(self.env.server.goals, split)

    def cache_image(self, url):
        from .image_transport import download_native_image
        dest = self.storage / "observations/webshop" / (hashlib.sha256(url.encode()).hexdigest()+".png")
        if dest.exists():
            return str(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        image = download_native_image(url)
        # Concurrent workers may request the same image; expose only complete files.
        import tempfile
        with image as img:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.png', delete=False) as f:
                temporary = Path(f.name)
            try:
                img.convert("RGB").save(temporary)
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)
        return str(dest)

    def observation(self, text):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(self.env.state["html"], "html.parser")
        images, labels = [], []
        # Preserve all native visible product images, including results-page images.
        for element_index, tag in enumerate(soup.find_all("img", src=True)):
            url = tag["src"]
            if tag.get("id") == "product-image":
                # Match native JavaScript's selected-option image updates using only
                # values embedded in the visible page, never hidden goal metadata.
                html = str(soup)
                om = re.search(r"let options = JSON.parse\(`(.*?)`\)", html)
                im = re.search(r"let option_to_image = JSON.parse\(`(.*?)`\)", html)
                if om and im:
                    selected = list(json.loads(om[1]).values())
                    mapping = json.loads(im[1])
                    for radio in soup.select('input[type="radio"]'):
                        value = radio.get("value")
                        if value in selected and mapping.get(value):
                            url = mapping[value]
                label = "current product"
            else:
                parent = tag.parent
                while parent and not parent.select_one(".product-link"):
                    parent = parent.parent
                link = parent.select_one(".product-link") if parent else None
                label = link.get_text(strip=True) if link else f"visible product {len(images)+1}"
            if not url.strip():
                # The native catalog/templates can emit <img src="">. There
                # are no image bytes to fetch. Keep the product and its actions,
                # explicitly represent the missing native source, and never
                # replace it with another product image or a synthetic bitmap.
                labels.append(f"Unavailable image: {label} (native page has an empty image source).")
                from .core import append_jsonl
                import time
                event_root = Path(os.environ.get('ADM_STORAGE', str(self.storage)))
                append_jsonl(event_root / 'native_empty_image_events.jsonl', {
                    'at': time.time(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                    'reason': 'empty_native_src', 'image_element_index': element_index,
                    'html_sha256': hashlib.sha256(self.env.state['html'].encode()).hexdigest(),
                })
                continue
            images.append(self.cache_image(url))
            labels.append(f"Image {len(images)}: {label}")
        available = self.env.get_available_actions()
        actions = [f"click[{x}]" for x in available["clickables"] if x != "search"]
        if available["has_search_bar"]:
            actions.insert(0, "search[YOUR QUERY]")
        return Observation(self.env.instruction_text, text + "\n" + "\n".join(labels), images, actions)

    def reset(self, record, seed):
        self.steps = 0
        # Remove any old session; otherwise SimServer keeps the purchased state.
        self.env.server.user_sessions.pop(str(record["index"]), None)
        text, _ = self.env.reset(record["index"])
        return self.observation(text)

    def step(self, action):
        available = self.env.get_available_actions()
        match = re.fullmatch(r"(search|click)\[(.+)\]", action)
        valid = bool(match and ((match[1] == "search" and available["has_search_bar"]) or
                               (match[1] == "click" and match[2].lower() in available["clickables"])))
        text, reward, done, _ = self.env.step(action)
        self.steps += 1
        # Do not feed the terminal page (which may contain reward internals) to a model.
        obs = Observation(self.env.instruction_text, "Episode finished.") if done else self.observation(text)
        return obs, float(reward), bool(done), {"success": reward == 1, "invalid": not valid}

    def close(self):
        self.env.close()


def make_environment(benchmark, root, storage, max_steps):
    return {"alfworld_text": ALFWorldText, "webshop": WebShop}[benchmark](root, storage, max_steps)
