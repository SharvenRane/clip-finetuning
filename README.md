# clip-finetuning

A compact finetuning harness for a CLIP style dual encoder, with zero shot
evaluation. It mirrors the structure of the original CLIP setup: two towers
map images and text into one shared space, embeddings are L2 normalized, and
similarity is a temperature scaled cosine. You finetune the towers on paired
data with a contrastive objective, then classify new images by matching them
against class prompts.

The whole thing is built to run on CPU in seconds. The encoders are tiny and
nothing downloads weights, so the test suite is fast and fully self contained.
The same code paths work with real backbones: the image tower consumes a
feature vector, which in production is the pooled output of a frozen vision
model, and in tests is a synthetic feature.

## What is inside

- `src/model.py` defines the dual encoder. An image tower projects a feature
  vector into the shared space. A text tower embeds token ids with a learned
  table, mean pools, then projects. A learned temperature (the logit scale)
  scales the cosine similarities, and it is clamped so it cannot blow up.
- `src/loss.py` is the symmetric InfoNCE objective. Matched pairs sit on the
  diagonal of the similarity matrix and act as positives, every other pair in
  the batch is a negative. The loss averages the image to text and text to
  image cross entropy.
- `src/data.py` generates synthetic data. One generator makes consistently
  paired images and captions that share a latent code, so the contrastive
  loss has real structure to fit. Another makes a separable classification
  set where every class owns a region of feature space and a distinct prompt.
- `src/trainer.py` runs the finetuning loop and reports per epoch loss and
  retrieval accuracy.
- `src/zeroshot.py` does zero shot classification: embed each image, embed
  every class prompt, pick the most similar class.
- `demo.py` runs the full path end to end and prints real numbers.

## How zero shot works here

The recognition step is the same one CLIP uses for open vocabulary tasks. You
build one prompt per class, embed all of them once, and for each image you
take the class whose prompt embedding is closest. After finetuning the dual
encoder on domain pairs, the image and prompt embeddings land near each other
when they belong to the same class, so the nearest prompt is the right label.

The realistic finetuning recipe, which the test and demo both follow, is to
pair each training image with its own class prompt, finetune on those pairs,
then evaluate zero shot on held out images using the same prompts.

## Running

Install the dependencies and run the tests:

```
pip install -r requirements.txt
python -m pytest tests/ -q
```

Run the end to end demo:

```
python demo.py
```

## What the tests check

These are behavior checks, not snapshots of magic numbers.

- Image and text embeddings are unit norm, and the two logit matrices are
  exact transposes of each other.
- The logit scale stays clamped even when forced to a huge value.
- The attention mask actually changes text pooling.
- The contrastive loss falls meaningfully over finetuning on paired data, and
  in batch retrieval accuracy rises.
- Zero shot classification on separable held out data clears chance by a wide
  margin after finetuning.

## A real run

The numbers below came from running `demo.py` on CPU with the default seeds.
They are reproductions of an actual run, not invented targets, and exact
values will shift with seeds and hardware.

```
first epoch loss     : 2.2122
last epoch loss      : 1.4823
chance accuracy      : 0.2000
zero shot before     : 0.5875
zero shot after      : 1.0000
```

The contrastive loss drops over training and zero shot accuracy on the held
out split reaches well above the five class chance rate of 0.2.

## Using a real backbone

To finetune against a real vision model, freeze it, run your images through
it, and feed the pooled features as `image_features` with
`CLIPConfig.image_feature_dim` set to that feature width. Swap the token id
text tower for a real tokenizer and a transformer text encoder if you want
full language coverage. The contrastive loss, the trainer, and the zero shot
evaluator stay exactly the same.
