from src.ops.reviewed_evaluation import safe_backup_overlap


def test_only_known_dataset_copy_can_overlap_with_sufficient_memory():
    copy = ['python', '-m', 'dvc', 'push', 'data/raw/coco2017/train2017.dvc',
            'data/raw/coco2017/val2017.dvc']
    assert safe_backup_overlap('backup_datasets', [copy], 2000 * 2**20)
    assert not safe_backup_overlap('backup_datasets', [copy], 900 * 2**20)
    assert not safe_backup_overlap('latent_cvae_train', [copy], 2000 * 2**20)
    assert not safe_backup_overlap('backup_datasets', [], 2000 * 2**20)
    assert not safe_backup_overlap('backup_datasets', [copy, ['python', '-m', 'src.models.train']], 2000 * 2**20)
