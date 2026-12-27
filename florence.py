"""Run Florence-2 vision tasks and draw the regions it finds."""

from __future__ import annotations

import os
from typing import Any

from PIL import Image, ImageDraw

MODEL_ID = os.getenv("FLORENCE_MODEL", "florence-community/Florence-2-base")

TASKS = {
    "Caption": "<CAPTION>",
    "Detailed caption": "<DETAILED_CAPTION>",
    "Object detection": "<OD>",
    "Read text (OCR)": "<OCR>",
    "Read text with regions": "<OCR_WITH_REGION>",
}
COLORS = ("#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000")


def load(model_id: str = MODEL_ID) -> tuple[Any, Any]:
    """Load the model on a GPU when there is one, otherwise on the CPU."""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    gpu = torch.cuda.is_available()
    model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16 if gpu else torch.float32)
    return model.to("cuda" if gpu else "cpu").eval(), AutoProcessor.from_pretrained(model_id)


def run(model, processor, image: Image.Image, task: str) -> Any:
    """Return text for caption and OCR tasks, or a dict of boxes and labels for region tasks."""
    import torch

    inputs = processor(text=task, images=image, return_tensors="pt").to(model.device, model.dtype)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=1024, num_beams=3, do_sample=False)
    text = processor.batch_decode(output, skip_special_tokens=False)[0]
    return processor.post_process_generation(text, task=task, image_size=image.size)[task]


def regions(result: Any) -> list[tuple[list[float], str]]:
    """Turn either kind of region result into polygons with labels."""
    if not isinstance(result, dict):
        return []
    labels = result.get("labels", [])
    if "quad_boxes" in result:
        return list(zip(result["quad_boxes"], labels, strict=False))
    boxes = result.get("bboxes", [])
    return [([x1, y1, x2, y1, x2, y2, x1, y2], label) for (x1, y1, x2, y2), label in zip(boxes, labels, strict=False)]


def draw(image: Image.Image, result: Any) -> Image.Image:
    """Draw labelled regions on a copy of the image."""
    canvas = image.copy()
    pen = ImageDraw.Draw(canvas)
    width = max(2, round(max(image.size) / 400))
    for number, (polygon, label) in enumerate(regions(result)):
        color = COLORS[number % len(COLORS)]
        pen.polygon([tuple(polygon[i : i + 2]) for i in range(0, len(polygon), 2)], outline=color, width=width)
        spot = (polygon[0] + width, max(polygon[1] - 12, 0))
        pen.rectangle(pen.textbbox(spot, label), fill=color)
        pen.text(spot, label, fill="white")
    return canvas
