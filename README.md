# Florence-2 Studio

A small app for Microsoft's [Florence-2](https://huggingface.co/florence-community/Florence-2-base) vision model. Upload an image to caption it, find objects or read its text.

[![CI](https://github.com/Swetanshu575/fine-tuuning-florence-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Swetanshu575/fine-tuuning-florence-model/actions/workflows/ci.yml)

> The repository name mentions fine-tuning, but this project runs the published model as it is. No fine-tuned weights are included.

| Task | Result |
| --- | --- |
| Caption, detailed caption | A sentence or a paragraph |
| Object detection | Labelled boxes drawn on the image |
| Read text (OCR) | Plain text |
| Read text with regions | Text with its position drawn on the image |

## Run it

```bash
git clone https://github.com/Swetanshu575/fine-tuuning-florence-model.git
cd fine-tuuning-florence-model
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker:

```bash
docker build -t florence-studio .
docker run -p 8501:8501 florence-studio
```

The app uses a GPU when it finds one and the CPU otherwise. The model is downloaded on the first run. For the larger model, set:

```bash
export FLORENCE_MODEL=florence-community/Florence-2-large
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `florence.py` | Model loading, tasks and drawing |
| `notebooks/florence_exploration.ipynb` | The Colab notebook this started from |
| `tests/` | Tests that run without the model |

## Licence

[MIT](LICENSE) for this code. The Florence-2 model has its own licence on its model page.
