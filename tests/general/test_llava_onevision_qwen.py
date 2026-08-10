import importlib
import os
import sys
import tempfile
import torch
import torch.nn as nn
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class TestLlavaOnevisionQwenRegistration(unittest.TestCase):

    def test_registration_and_model_arch(self):
        from swift.model import MODEL_MAPPING, MLLMModelType
        from swift.template import TEMPLATE_MAPPING, TemplateType
        from swift.template.templates.llava import LlavaOnevisionQwenTemplate

        model_meta = MODEL_MAPPING[MLLMModelType.llava_onevision_qwen]
        self.assertEqual(model_meta.template, TemplateType.llava_onevision_qwen)
        self.assertIs(TEMPLATE_MAPPING[TemplateType.llava_onevision_qwen].template_cls, LlavaOnevisionQwenTemplate)
        self.assertEqual(model_meta.architectures, ['LlavaQwenForCausalLM'])
        self.assertEqual(model_meta.tags, ['vision'])
        self.assertEqual(model_meta.model_arch.arch_name, 'llava_qwen')
        self.assertEqual(model_meta.model_arch.vision_tower, ['model.vision_tower'])
        self.assertIn('model.mm_projector', model_meta.model_arch.aligner)
        self.assertIn('model.image_newline', model_meta.model_arch.aligner)
        self.assertIn('model.layers', model_meta.model_arch.language_model)
        self.assertIn('lm_head', model_meta.model_arch.language_model)

        model_names = {
            model.hf_model_id.rsplit('/', 1)[-1]
            for group in model_meta.model_groups
            for model in group.models
        }
        self.assertEqual(model_names, {'llava-onevision-qwen2-0.5b-ov', 'llava-onevision-qwen2-7b-ov'})

    def test_local_checkpoint_name_selects_dedicated_registration(self):
        from swift.model import MLLMModelType
        from swift.model.model_meta import get_matched_model_meta, get_matched_model_types

        model_meta = get_matched_model_meta(os.path.join('checkpoints', 'llava-onevision-qwen2-7b-ov'))
        self.assertEqual(model_meta.model_type, MLLMModelType.llava_onevision_qwen)

        # Both original LLaVA-NeXT families publish the same architecture string. A
        # renamed local directory therefore needs an explicit --model_type, while the
        # two registered OneVision basenames above remain unambiguous.
        self.assertIsNone(get_matched_model_meta(os.path.join('checkpoints', 'renamed-onevision')))
        matched_types = get_matched_model_types(['LlavaQwenForCausalLM'])
        self.assertIn(MLLMModelType.llava_next_qwen, matched_types)
        self.assertIn(MLLMModelType.llava_onevision_qwen, matched_types)

    def test_multimodal_lora_regex_skips_standalone_aligner_parameter(self):
        from swift.model import MODEL_MAPPING, MLLMModelType
        from swift.utils import freeze_parameters, get_multimodal_target_regex

        class DummyInnerModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(4, 4)])
                self.embed_tokens = nn.Embedding(8, 4)
                self.norm = nn.LayerNorm(4)
                self.mm_projector = nn.Linear(4, 4)
                self.vision_resampler = nn.Identity()
                self.image_newline = nn.Parameter(torch.zeros(4))
                self.vision_tower = nn.Linear(4, 4)

        class DummyModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.model = DummyInnerModel()
                self.lm_head = nn.Linear(4, 8)
                self.model_meta = MODEL_MAPPING[MLLMModelType.llava_onevision_qwen]

        model = DummyModel()
        regex = get_multimodal_target_regex(model, freeze_llm=True, freeze_vit=True, freeze_aligner=False)
        self.assertIn('model\\.mm_projector', regex)
        self.assertNotIn('image_newline', regex)

        llm_regex = get_multimodal_target_regex(DummyModel())
        self.assertIn('model\\.layers', llm_regex)
        self.assertNotIn('mm_projector', llm_regex)

        model_arch = model.model_meta.model_arch
        freeze_parameters(model, 0, model_arch.aligner)
        self.assertFalse(model.model.mm_projector.weight.requires_grad)
        self.assertFalse(model.model.image_newline.requires_grad)
        self.assertTrue(model.model.layers[0].weight.requires_grad)
        self.assertTrue(model.model.vision_tower.weight.requires_grad)

        llm_frozen_model = DummyModel()
        freeze_parameters(llm_frozen_model, 0, model_arch.language_model)
        self.assertFalse(llm_frozen_model.model.layers[0].weight.requires_grad)
        self.assertFalse(llm_frozen_model.model.embed_tokens.weight.requires_grad)
        self.assertFalse(llm_frozen_model.model.norm.weight.requires_grad)
        self.assertFalse(llm_frozen_model.lm_head.weight.requires_grad)
        self.assertTrue(llm_frozen_model.model.mm_projector.weight.requires_grad)
        self.assertTrue(llm_frozen_model.model.vision_tower.weight.requires_grad)

    def test_lora_llm_filter_includes_standalone_image_newline(self):
        from swift.model import MODEL_MAPPING, MLLMModelType
        from swift.tuner_plugin.lora_llm import is_vit_aligner_param

        model_arch = MODEL_MAPPING[MLLMModelType.llava_onevision_qwen].model_arch
        self.assertTrue(is_vit_aligner_param(model_arch, 'model.image_newline'))
        self.assertTrue(is_vit_aligner_param(model_arch, 'base_model.model.model.image_newline'))
        self.assertTrue(is_vit_aligner_param(model_arch, 'base_model.model.model.mm_projector.0.weight'))
        self.assertFalse(is_vit_aligner_param(model_arch, 'base_model.model.model.image_newline_extra'))
        self.assertFalse(is_vit_aligner_param(model_arch, 'base_model.model.model.image_newline_extra.weight'))


class TestLlavaOnevisionQwenTemplate(unittest.TestCase):

    def test_encode_does_not_require_live_model(self):
        from swift.template import Template
        from swift.template.templates.llava import LlavaOnevisionQwenTemplate

        template = object.__new__(LlavaOnevisionQwenTemplate)
        template.model = None
        self.assertFalse(template.use_model)
        image_processor = object()
        config = object()
        template.processor = SimpleNamespace(image_processor=image_processor)
        template.model_info = SimpleNamespace(config=config, torch_dtype=torch.float16)
        image = SimpleNamespace(size=(32, 24))
        process_call = {}

        def process_images(images, received_processor, received_config):
            process_call['args'] = (images, received_processor, received_config)
            return torch.ones(1, 2, 3, dtype=torch.float32)

        fake_mm_utils = SimpleNamespace(process_images=process_images)
        with patch.object(Template, '_encode', return_value={'input_ids': [1]}), \
                patch.dict(sys.modules, {'llava': SimpleNamespace(), 'llava.mm_utils': fake_mm_utils}):
            encoded = template._encode(SimpleNamespace(images=[image]))

        self.assertIs(process_call['args'][0][0], image)
        self.assertIs(process_call['args'][1], image_processor)
        self.assertIs(process_call['args'][2], config)
        self.assertEqual(encoded['images'].shape, (2, 3))
        self.assertEqual(encoded['images'].dtype, torch.float16)
        self.assertEqual(encoded['image_sizes'], [(32, 24)])

    def test_batch_two_sets_one_modality_per_sample(self):
        from swift.template.templates.llava import LlavaOnevisionQwenTemplate, LLavaTemplate

        template = object.__new__(LlavaOnevisionQwenTemplate)
        batch = [
            {'image_sizes': [(32, 24)], 'images': object()},
            {'image_sizes': [(48, 36)], 'images': object()},
        ]
        with patch.object(LLavaTemplate, '_data_collator', return_value={'input_ids': object()}):
            collated = template._data_collator(batch)
        self.assertEqual(collated['modalities'], ['image', 'image'])

    def test_zero_or_multiple_images_raise_before_encoding(self):
        from swift.template.templates.llava import LlavaOnevisionQwenTemplate

        template = object.__new__(LlavaOnevisionQwenTemplate)
        for images in ([], [object(), object()]):
            with self.subTest(num_images=len(images)):
                with self.assertRaisesRegex(ValueError, 'exactly one image per sample'):
                    template._encode(SimpleNamespace(images=images))

    def test_collator_rejects_cached_multi_image_sample(self):
        from swift.template.templates.llava import LlavaOnevisionQwenTemplate

        template = object.__new__(LlavaOnevisionQwenTemplate)
        batch = [{'image_sizes': [(32, 24), (48, 36)], 'images': object()}]
        with self.assertRaisesRegex(ValueError, 'exactly one image per sample'):
            template._data_collator(batch)


class TestLlavaOnevisionQwenLoader(unittest.TestCase):

    def test_local_repo_path_is_required(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader

        loader = object.__new__(LlavaOnevisionQwenLoader)
        loader.local_repo_path = None
        with self.assertRaisesRegex(ValueError, 'local_repo_path'):
            loader._prepare_local_repo()

    def test_already_imported_llava_must_come_from_selected_repo(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader

        with tempfile.TemporaryDirectory() as repo_path:
            os.mkdir(os.path.join(repo_path, 'llava'))
            loader = object.__new__(LlavaOnevisionQwenLoader)
            loader.local_repo_path = repo_path
            wrong_llava = SimpleNamespace(__file__=os.path.join('another-repo', 'llava', '__init__.py'))
            with patch.dict(sys.modules, {'llava': wrong_llava}):
                with self.assertRaisesRegex(RuntimeError, 'already imported'):
                    loader._prepare_local_repo()

    def test_selected_import_is_temporary_and_does_not_expose_vendored_trl(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader

        with tempfile.TemporaryDirectory() as repo_path, tempfile.TemporaryDirectory() as site_path:
            llava_dir = os.path.join(repo_path, 'llava')
            vendored_trl_dir = os.path.join(repo_path, 'trl')
            normal_trl_dir = os.path.join(site_path, 'trl')
            os.mkdir(llava_dir)
            os.mkdir(vendored_trl_dir)
            os.mkdir(normal_trl_dir)
            for package_dir, marker in ((llava_dir, 'selected'), (vendored_trl_dir, 'vendored'),
                                        (normal_trl_dir, 'normal')):
                with open(os.path.join(package_dir, '__init__.py'), 'w', encoding='utf-8') as package_file:
                    package_file.write(f'ORIGIN = {marker!r}\n')

            loader = object.__new__(LlavaOnevisionQwenLoader)
            loader.local_repo_path = repo_path
            repo_path = os.path.abspath(repo_path)
            clean_sys_path = [site_path]
            clean_sys_path.extend(path for path in sys.path if os.path.abspath(path or os.curdir) != repo_path)

            with patch.object(sys, 'path', clean_sys_path), patch.dict(sys.modules):
                sys.modules.pop('llava', None)
                sys.modules.pop('trl', None)
                self.assertEqual(loader._prepare_local_repo(), repo_path)
                self.assertNotIn(repo_path, sys.path)
                self.assertEqual(sys.modules['llava'].ORIGIN, 'selected')

                imported_trl = importlib.import_module('trl')
                self.assertEqual(imported_trl.ORIGIN, 'normal')
                self.assertFalse(os.path.realpath(imported_trl.__file__).startswith(os.path.realpath(repo_path)))

    def test_already_imported_selected_llava_does_not_touch_sys_path(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader

        with tempfile.TemporaryDirectory() as repo_path:
            os.mkdir(os.path.join(repo_path, 'llava'))
            loader = object.__new__(LlavaOnevisionQwenLoader)
            loader.local_repo_path = repo_path
            selected_llava = SimpleNamespace(__file__=os.path.join(repo_path, 'llava', '__init__.py'))
            original_sys_path = sys.path.copy()
            with patch.object(sys, 'path', original_sys_path.copy()), \
                    patch.dict(sys.modules, {'llava': selected_llava}):
                loader._prepare_local_repo()
                self.assertEqual(sys.path, original_sys_path)

    def test_config_uses_source_class_without_replacing_vision_tower(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader
        from swift.model.register import ModelLoader

        config = SimpleNamespace(mm_vision_tower='/checkpoints/siglip-so400m-patch14-384')
        fake_config_cls = object()
        with tempfile.TemporaryDirectory() as repo_path:
            os.mkdir(os.path.join(repo_path, 'llava'))
            fake_llava = SimpleNamespace(
                __file__=os.path.join(repo_path, 'llava', '__init__.py'), LlavaQwenConfig=fake_config_cls)
            loader = object.__new__(LlavaOnevisionQwenLoader)
            loader.local_repo_path = repo_path
            loader.auto_config_cls = None
            with patch.object(sys, 'path', sys.path.copy()), \
                    patch.dict(sys.modules, {'llava': fake_llava,
                                             'llava.model': SimpleNamespace(),
                                             'llava.model.language_model': SimpleNamespace(),
                                             'llava.model.language_model.llava_qwen': fake_llava}), \
                    patch.object(ModelLoader, 'get_config', return_value=config):
                loaded_config = loader.get_config('checkpoint')

        self.assertIs(loaded_config, config)
        self.assertIs(loader.auto_config_cls, fake_config_cls)
        self.assertEqual(config.mm_vision_tower, '/checkpoints/siglip-so400m-patch14-384')

    def test_model_load_preserves_vision_tower_and_uses_tokenizer_length(self):
        from swift.model.models.llava import LlavaOnevisionQwenLoader
        from swift.model.register import ModelLoader

        class DummyTower:
            is_loaded = True
            image_processor = object()

        class DummyModel:

            def __init__(self):
                self.device = torch.device('cpu')
                self.generate = lambda *args, **kwargs: None
                self.tower = DummyTower()
                self.resized_to = None

            def get_vision_tower(self):
                return self.tower

            def resize_token_embeddings(self, size):
                self.resized_to = size

        class DummyTokenizer:

            def __len__(self):
                return 17

        class DummyProcessor:

            def __init__(self):
                self.tokenizer = DummyTokenizer()
                self.image_processor = None

            def __len__(self):
                raise AssertionError('The loader must use processor.tokenizer length.')

        config = SimpleNamespace(mm_vision_tower='/checkpoints/siglip-so400m-patch14-384')
        model = DummyModel()
        processor = DummyProcessor()

        with tempfile.TemporaryDirectory() as repo_path:
            os.mkdir(os.path.join(repo_path, 'llava'))
            loader = object.__new__(LlavaOnevisionQwenLoader)
            loader.local_repo_path = repo_path
            loader.auto_model_cls = None
            fake_model_cls = object()
            fake_llava = SimpleNamespace(
                __file__=os.path.join(repo_path, 'llava', '__init__.py'), LlavaQwenForCausalLM=fake_model_cls)
            with patch.object(sys, 'path', sys.path.copy()), \
                    patch.dict(sys.modules, {'llava': fake_llava,
                                             'llava.model': SimpleNamespace(),
                                             'llava.model.language_model': SimpleNamespace(),
                                             'llava.model.language_model.llava_qwen': fake_llava}), \
                    patch.object(ModelLoader, 'get_model', return_value=model):
                loaded_model = loader.get_model('checkpoint', config, processor, {})

        self.assertIs(loaded_model, model)
        self.assertIs(loader.auto_model_cls, fake_model_cls)
        self.assertEqual(config.mm_vision_tower, '/checkpoints/siglip-so400m-patch14-384')
        self.assertEqual(model.resized_to, 17)
        self.assertIs(processor.image_processor, model.tower.image_processor)


if __name__ == '__main__':
    unittest.main()
