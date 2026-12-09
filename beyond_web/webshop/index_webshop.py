"""Stream official full-catalog document construction; leave task/reward logic unchanged."""
import json
import os
import random
from pathlib import Path

from tqdm import tqdm

storage = Path(os.environ["ADM_STORAGE"])
import web_agent_site.utils as utils
utils.DEFAULT_FILE_PATH = str(storage / "data/webshop/items_shuffle.json")
utils.DEFAULT_ATTR_PATH = str(storage / "data/webshop/items_ins_v2.json")
utils.HUMAN_ATTR_PATH = str(storage / "data/webshop/items_human_ins.json")
from web_agent_site.engine.engine import load_products

random.seed(233)
products, *_ = load_products(filepath=utils.DEFAULT_FILE_PATH)
out = storage / "data/webshop/resources"
out.mkdir(parents=True, exist_ok=True)
with (out / "documents.jsonl").open("w") as f:
    for product in tqdm(products):
        options = [f"{name}: {', '.join(values)}" for name, values in product.get("options", {}).items()]
        doc = {"id": product["asin"]}
        # Exact original formatter uses ', and ' for the option clause.
        doc["contents"] = " ".join([product["Title"], product["Description"], product["BulletPoints"][0],
                                    ", and ".join(options)]).lower()
        doc["product"] = product
        f.write(json.dumps(doc) + "\n")
print("Indexed document count:", len(products), flush=True)
