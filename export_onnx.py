import torch
from torch import nn

import torch.nn.functional as F

from config import PROJECT_DIR, MEAN, STD, IMAGE_SIZE


class DeployModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.model(x)


def export_onnx(model: nn.Module):
    torch.onnx.export(DeployModel(model).cpu().eval(), torch.zeros(1, 3, 256, 256), str(PROJECT_DIR / "model.onnx"),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    print("Model exported successfully")