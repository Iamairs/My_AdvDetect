"""比较一次单图分类和包含分类的完整检测耗时。只读正常开发图。"""

from time import perf_counter_ns

import numpy as np
import torch
import yaml

from single073 import Detector, b
from ops073 import HERE, OUT
from fit073 import SEEDS
from stages071 import stamp

CFG = yaml.safe_load((HERE / "timing.yaml").read_text(encoding="utf-8"))


@torch.inference_mode()
def main():
    b.setup(SEEDS[0])
    data = b.source_data()
    b.check(CFG["split"] == "dev", "development only")
    x = b.load_clean(data, CFG["split"])[0].cpu().numpy()
    b.check(b.hash_array(x) == b.read(OUT / "fit.json")["dev_pixels"], "normal development")
    net = b.checked_model()
    pace = data.Pace()

    def classifier(image):
        a = np.array(image[None], copy=True)
        b.validate(a)
        return {"prediction": int(net(torch.from_numpy(a).to(b.DEV))[0].argmax())}

    models = {
        k: (classifier if k == "classifier" else Detector(method=k, rule=CFG["rule"], net=net))
        for k in CFG["include"]
    }
    sizes = {k: sum(u.numel() for u in m.probe.parameters()) for k, m in models.items() if k != "classifier"}
    keys = list(models)
    times = {k: [] for k in keys}
    n = CFG["warmup_images"]
    for j, image in enumerate(np.concatenate([x[:n], x])):
        shift = j % len(keys)
        values = []
        with b.paced(pace):
            torch.cuda.synchronize()
            for k in keys[shift:] + keys[:shift]:
                start = perf_counter_ns()
                one = models[k](image)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1e6
                values.append(one["prediction"])
                if j >= n:
                    times[k].append(elapsed)
        b.check(len(set(values)) == 1, "classification must match")
    stats = {
        k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), n=len(v)) for k, v in times.items()
    }
    summary = dict(
        at=stamp(),
        config=CFG,
        parameters=sizes,
        gpu=torch.cuda.get_device_name(),
        milliseconds=stats,
        peak=pace.maximum,
        rest=pace.rest,
    )
    print(summary, flush=True)
    b.write(OUT / "results" / "latency.json", summary)


if __name__ == "__main__":
    main()
