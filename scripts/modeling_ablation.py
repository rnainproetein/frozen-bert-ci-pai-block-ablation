import torch.nn as nn
from transformers import AutoModel


FEATURES = ("S", "P", "R", "M", "F")
ABLATION_MAP = {
    "Full": [],
    "No-L1-4": [0, 1, 2, 3],
    "No-L5-8": [4, 5, 6, 7],
    "No-L9-12": [8, 9, 10, 11],
    "Only-L1-4": [4, 5, 6, 7, 8, 9, 10, 11],
    "Only-L5-8": [0, 1, 2, 3, 8, 9, 10, 11],
    "Only-L9-12": [0, 1, 2, 3, 4, 5, 6, 7],
}


class IdentityLayer(nn.Module):
    """Bypass a Transformer layer using the tensor contract of BertEncoder."""

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class BertWithAblationClassifier(nn.Module):
    def __init__(self, model_name, num_classes, ablate_layers=None):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.ablate_layers = list(ablate_layers) if ablate_layers else []

        for param in self.bert.parameters():
            param.requires_grad = False

        for index in self.ablate_layers:
            self.bert.encoder.layer[index] = IdentityLayer()

        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        output_hidden_states=False,
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=output_hidden_states,
        )
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        if output_hidden_states:
            return logits, outputs.hidden_states
        return logits
