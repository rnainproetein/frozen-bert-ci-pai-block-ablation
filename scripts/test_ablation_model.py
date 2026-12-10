import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer
from transformers.models.bert.modeling_bert import BertLayer

from modeling_ablation import BertWithAblationClassifier, IdentityLayer


class TestAblationModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = Path(__file__).resolve().parents[1] / "bert-base-chinese"
        cls.tokenizer = AutoTokenizer.from_pretrained(
            cls.model_path, local_files_only=True
        )
        cls.inputs = cls.tokenizer("气和玉烛睿化著鸿明", return_tensors="pt")
        cls.ablate_layers = [0, 1, 2, 3]
        cls.full_model = BertWithAblationClassifier(cls.model_path, 74, [])
        cls.ablated_model = BertWithAblationClassifier(
            cls.model_path, 74, cls.ablate_layers
        )
        cls.ablated_model.classifier.load_state_dict(
            cls.full_model.classifier.state_dict()
        )
        cls.full_model.eval()
        cls.ablated_model.eval()

    def test_model_has_twelve_layers_and_thirteen_representations(self):
        self.assertEqual(self.full_model.bert.config.num_hidden_layers, 12)
        self.assertEqual(self.full_model.bert.config.hidden_size, 768)
        with torch.no_grad():
            logits, hidden_states = self.full_model(
                **self.inputs, output_hidden_states=True
            )
        self.assertEqual(logits.shape, (1, 74))
        self.assertEqual(len(hidden_states), 13)
        expected_shape = (1, self.inputs["input_ids"].shape[1], 768)
        for representation in hidden_states:
            self.assertEqual(representation.shape, expected_shape)

    def test_identity_layer_is_exact_and_shape_preserving(self):
        layer = IdentityLayer()
        hidden_states = torch.randn(2, 5, 768)
        output = layer(hidden_states, attention_mask=torch.ones(2, 5))
        self.assertIs(output, hidden_states)
        self.assertEqual(output.shape, hidden_states.shape)
        self.assertTrue(torch.equal(output, hidden_states))

    def test_target_layers_are_replaced_without_original_parameters(self):
        for index in self.ablate_layers:
            layer = self.ablated_model.bert.encoder.layer[index]
            self.assertIsInstance(layer, IdentityLayer)
            self.assertNotIsInstance(layer, BertLayer)
            self.assertEqual(sum(parameter.numel() for parameter in layer.parameters()), 0)

    def test_untargeted_layers_and_embeddings_keep_original_weights(self):
        for index, layer in enumerate(self.full_model.bert.encoder.layer):
            if index in self.ablate_layers:
                continue
            reference = layer.state_dict()
            actual = self.ablated_model.bert.encoder.layer[index].state_dict()
            self.assertEqual(reference.keys(), actual.keys())
            for key in reference:
                self.assertTrue(torch.equal(reference[key], actual[key]), key)
        reference = self.full_model.bert.embeddings.state_dict()
        actual = self.ablated_model.bert.embeddings.state_dict()
        for key in reference:
            self.assertTrue(torch.equal(reference[key], actual[key]), key)

    def test_backbone_is_frozen_and_classifier_receives_gradients(self):
        self.ablated_model.classifier.zero_grad(set_to_none=True)
        logits = self.ablated_model(**self.inputs)
        logits.sum().backward()
        self.assertIsNotNone(self.ablated_model.classifier.weight.grad)
        self.assertIsNotNone(self.ablated_model.classifier.bias.grad)
        self.assertGreater(
            float(self.ablated_model.classifier.weight.grad.abs().sum()), 0.0
        )
        for parameter in self.ablated_model.bert.parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)

    def test_ablation_changes_representation_with_same_classifier(self):
        with torch.no_grad():
            full_logits, full_hidden = self.full_model(
                **self.inputs, output_hidden_states=True
            )
            ablated_logits, ablated_hidden = self.ablated_model(
                **self.inputs, output_hidden_states=True
            )
        self.assertFalse(torch.allclose(full_hidden[-1], ablated_hidden[-1]))
        self.assertFalse(torch.allclose(full_logits, ablated_logits))


if __name__ == "__main__":
    unittest.main(verbosity=2)
