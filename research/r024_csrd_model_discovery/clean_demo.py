"""Run the independent no-layer-list setup on the AConvNet checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
import yaml

from fit import fit_detector
from run import ROOT,clean_batches,read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out = parser.parse_args().run
    cfg = yaml.safe_load((out/'config.yaml').read_text(encoding='utf-8'))
    cfg['candidate_widths'] = [64]
    source = ROOT/cfg['source_snapshot']
    sys.path[:0] = [str(source),str(source/'src')]
    from advdetect.datasets.mstar import MstarImages,validate_classifier_dataset
    from advdetect.models.mstar import MstarClassifier
    from advdetect.utils.artifacts import sha256_file
    base,weights = ROOT/cfg['dataset'], ROOT/cfg['weights']
    path = weights/cfg['architecture_probe_checkpoint']
    if sha256_file(path)!=read(out/'discovered.json')['aconvnet_structure_only']['checkpoint_sha256']:
        raise ValueError('Demonstration checkpoint identity differs')
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    validate_classifier_dataset(checkpoint,base)
    train,test = MstarImages(base/'train'),MstarImages(base/'test')
    dev,cal,ev = [np.asarray(read(out/'split.json')[k]) for k in ('development','calibration','evaluation')]
    manifest = read(base/'conversion_manifest.json')
    records = {row['output']:row['parent_scene'] for row in manifest['records']}
    groups = [records[Path(test.dataset.samples[i][0]).relative_to(base).as_posix()] for i in dev]
    scene_sets = [{records[Path(test.dataset.samples[i][0]).relative_to(base).as_posix()] for i in ids}
                  for ids in (dev,cal,ev)]
    if len(set.union(*scene_sets))!=sum(map(len,scene_sets)):
        raise ValueError('Demo scene overlap')
    torch.set_num_threads(4)

    def batches(ids):
        return clean_batches(Subset(test,ids.tolist()),cfg['batch_size'])

    classifier=MstarClassifier(checkpoint)
    detector,info=fit_detector(classifier,torch.stack([train[i][0] for i in (0,1)]),len(train.classes),
                                clean_batches(train,cfg['batch_size']),train.targets,batches(dev),
                                np.asarray(test.targets)[dev],groups,batches(cal),cfg,torch.device(cfg['device']))
    predictions,scores,alarms=detector.predict(batches(ev))
    np.savez_compressed(out/'aconvnet_clean_demo.npz',scores=scores,alarms=alarms,ids=ev,predictions=predictions)
    info.update(checkpoint=path.name,n_evaluation=len(ev),normal_alarms=int(alarms.sum()),threshold=detector.threshold,
                normal_accuracy=float((predictions==np.asarray(test.targets)[ev]).mean()))
    (out/'aconvnet_clean_demo.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(info,flush=True)


if __name__=='__main__':
    main()
