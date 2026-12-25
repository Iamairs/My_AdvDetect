"""Wait for the preceding GPU batch before checking thermal headroom."""
import argparse
import time
import torch
import yaml

from common051 import HERE, P, Q, OUT, TAGS, data, setup, classifier, require, hashes
from capture051 import capture, run, coordinates

RUNTIME = yaml.safe_load((HERE/"runtime.yaml").read_text("utf-8"))


class SynchronousPace(data.Pace):
    def __call__(self):
        torch.cuda.synchronize()
        time.sleep(RUNTIME["rest_after_batch_s"])
        self.rest += RUNTIME["rest_after_batch_s"]
        super().__call__()


def start(tags):
    setup()
    if not (OUT/"inputs.json").exists():
        run([])
    require(RUNTIME["thermal"]["limit"] <= data.P["thermal"]["limit"], "temperature limit")
    data.P["thermal"] = RUNTIME["thermal"].copy()
    normal = data.clean("normal")
    net, pace = classifier(), SynchronousPace()
    coords = coordinates(max(Q["counts"]))
    for tag in tags:
        capture(net, tag, normal, pace, coords)
        data.write(OUT/"runtime.json", dict(source=hashes("paced051.py", "runtime.yaml"),
                                            **RUNTIME, last=tag, peak_C=pace.maximum))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    require(set(args.tags) <= set(Q["priority"] + Q["controls"] + ["q8_"+t for t in TAGS]), "tag")
    start(args.tags or Q["priority"])
