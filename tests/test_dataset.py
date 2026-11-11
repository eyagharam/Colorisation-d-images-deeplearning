from PIL import Image
from src.data.dataset import CocoLabDataset
from src.data.splits import make_splits


def test_manifest_and_lazy_dataset(tmp_path):
    raw=tmp_path/'raw';train=raw/'train2017';test=raw/'val2017'
    train.mkdir(parents=True);test.mkdir(parents=True)
    for i in range(12):
        Image.new('RGB',(90,70),(i*10,30,100)).save(train/f'{i:04}.jpg')
    for i in range(3):
        Image.new('RGB',(90,70),(i*10,40,130)).save(test/f'test_{i:04}.jpg')
    out=tmp_path/'processed'
    result=make_splits(train,test,out,seed=42,validation_fraction=0.25)
    assert (result['train'],result['validation'],result['test'])==(9,3,3)
    data=CocoLabDataset(out/'train.csv',size=64,limit=4)
    a,b=data[0]
    assert a.shape==(1,64,64) and b.shape==(2,64,64)
