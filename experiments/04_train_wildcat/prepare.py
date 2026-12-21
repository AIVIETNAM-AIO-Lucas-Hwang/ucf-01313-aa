"""Stage FF++ c23 only. Copy selected PNG bytes in archive order to the local SSD."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import argparse

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / '01_reproduce_ucf/data/manifests'
CACHE = HERE / 'cache'
PACK = CACHE / 'ff_train_val.zip'


def records():
    raw = json.loads((MANIFEST / 'FaceForensics++.json').read_text())['FaceForensics++']
    val = json.loads((MANIFEST / 'FF-validation.json').read_text())['FF-validation']
    def names(section):
        return [p.split('FaceForensics++/', 1)[1] for video in section.values() for p in video['frames']]
    train = {k: names(v['train']['c23']) for k,v in raw.items()}
    valid = {k: names(v['test']) for k,v in val.items()}
    for k in train:
        if set(valid[k]) != set(names(raw[k]['val']['c23'])):
            raise ValueError(f'Validation split mismatch for {k}')
    def ids(split):
        return {i for paths in split.values() for p in paths for i in p.split('/')[-2].split('_')}
    if ids(train) & ids(valid):
        raise ValueError('Shared FF++ source videos across train and validation')
    return train, valid


def prepare(root):
    CACHE.mkdir(exist_ok=True)
    train, val = records()
    paths = {p for split in [train,val] for values in split.values() for p in values}
    masks = {p.replace('/frames/', '/masks/') for k,v in train.items() if k != 'FF-real' for p in v}
    print('train:', {k:len(v) for k,v in train.items()}, 'val:', sum(map(len,val.values())),
          'masks:', len(masks), 'source video overlap: 0', flush=True)
    expected = paths | masks
    if PACK.exists():
        with ZipFile(PACK) as z:
            if set(z.namelist()) != expected:
                raise ValueError('Stale FF++ cache')
        return
    tmp = PACK.with_suffix('.tmp')
    with ZipFile(root / 'FaceForensics++.zip') as source:
        entries = sorted((source.getinfo(p) for p in expected), key=lambda i: i.header_offset)
        with ZipFile(tmp, 'w', compression=ZIP_STORED) as out:
            for i, info in enumerate(entries, 1):
                out.writestr(info.filename, source.read(info))
                if i % 25000 == 0:
                    print(i, '/', len(entries), flush=True)
    tmp.replace(PACK)
    print('Staged', PACK.stat().st_size, 'bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    prepare(parser.parse_args().root)
