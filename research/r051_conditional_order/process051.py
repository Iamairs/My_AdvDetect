"""Read a finished capture and run the single-image and disjoint-position diagnostics."""
import argparse
from common051 import Q, TAGS, OUT, setup, data, require
from ablate051 import C, K, prefixes
from scores051 import compute
from diagnose051 import analyze
from order051 import trained
from split051 import process


def main(tags):
    setup()
    (OUT/"mechanism").mkdir(exist_ok=True)
    normal, model = data.clean("normal"), trained()
    for tag in tags:
        compute(tag, model, normal, K, Q["counts"])
        analyze(tag, normal, model)
        if tag in Q["priority"]:
            prefixes(tag, model, normal)
        process(tag, normal, model)


if __name__ == "__main__":
    options = Q["priority"]+Q["controls"]+["q8_"+t for t in C["quantized"]]
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    require(set(args.tags) <= set(options), "unknown group")
    main(args.tags or options)
