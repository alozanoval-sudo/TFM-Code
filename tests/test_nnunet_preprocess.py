"""Regression checks for the fixed-plan preprocessing setup."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'entrenamiento' / 'nnunet.py'
spec = importlib.util.spec_from_file_location('tfm_nnunet', SCRIPT)
nnunet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nnunet)


class PreprocessingMetadataTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name)
        self.raw = self.workspace / 'datasets/nnUNet_raw/Dataset995_Test'
        self.raw.mkdir(parents=True)
        self.dataset = {'channel_names': {'0': 'FLAIR', '1': 'T1', '2': 'T2'},
                        'labels': {'background': 0, 'lesion': 1}, 'numTraining': 2,
                        'file_ending': '.nii.gz'}
        self.splits = [{'train': ['case_a'], 'val': ['case_b']}]
        (self.raw / 'dataset.json').write_text(json.dumps(self.dataset), encoding='utf8')
        (self.raw / 'splits_final.json').write_text(json.dumps(self.splits), encoding='utf8')
        self.preprocessed = self.workspace / 'datasets/nnUNet_preprocessed/Dataset995_Test'

    def test_metadata_is_copied_before_preprocessing(self):
        def fake_docker(workspace, command, **kwargs):
            if command[0] == 'nnUNetv2_preprocess':
                dataset = json.loads((self.preprocessed / 'dataset.json').read_text(encoding='utf8'))
                splits = json.loads((self.preprocessed / 'splits_final.json').read_text(encoding='utf8'))
                plan = json.loads((self.preprocessed / 'nnUNetPlans_5GB.json').read_text(encoding='utf8'))
                self.assertEqual(dataset, self.dataset)
                self.assertEqual(splits, self.splits)
                self.assertEqual(plan['dataset_name'], 'Dataset995_Test')

        with patch.object(nnunet, 'docker', side_effect=fake_docker) as docker:
            nnunet.preprocess(self.workspace, 995)
        self.assertEqual(docker.call_count, 2)

    def test_existing_different_metadata_is_not_overwritten(self):
        self.preprocessed.mkdir(parents=True)
        (self.preprocessed / 'dataset.json').write_text('{"different": true}', encoding='utf8')
        with patch.object(nnunet, 'docker'):
            with self.assertRaisesRegex(ValueError, 'metadata differs'):
                nnunet.preprocess(self.workspace, 995)
        self.assertEqual(json.loads((self.preprocessed / 'dataset.json').read_text()), {'different': True})


if __name__ == '__main__':
    unittest.main()
