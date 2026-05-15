# 10 Explainability Export

## Purpose

Export a graph-level explanation for a single test sample.

The explanation should show:

1. Casebase arguments.
2. Target arguments.
3. New image argument.
4. Base scores.
5. Final strengths.
6. Support edges.
7. Attack edges.
8. Irrelevance attacks from the new image.

## Required function

```python
def export_explanation_graph(
    model,
    x_single,
    y_true,
    casebase_images,
    casebase_labels,
    output_path,
    threshold=0.25,
):
    """Export JSON graph explanation for one sample."""
```

## JSON schema

```json
{
  "true_label": 0,
  "predicted_label": 0,
  "target_strengths": [0.1, 0.2],
  "nodes": [
    {
      "id": 0,
      "type": "casebase",
      "label": 0,
      "base_score": 0.9,
      "final_strength": 0.8
    },
    {
      "id": 50,
      "type": "target",
      "label": 0,
      "base_score": 0.3,
      "final_strength": 1.2
    },
    {
      "id": "new",
      "type": "new_case",
      "label": null,
      "base_score": 0.7
    }
  ],
  "edges": [
    {
      "source": 0,
      "target": 50,
      "weight": 0.8,
      "relation": "support"
    },
    {
      "source": 7,
      "target": 50,
      "weight": -0.5,
      "relation": "attack"
    },
    {
      "source": "new",
      "target": 7,
      "weight": -0.9,
      "relation": "irrelevance_attack"
    }
  ]
}
```

## Filtering

Only include edges where:

```python
abs(weight) >= threshold
```

Default:

```text
threshold = 0.25
```

## Optional visualization

Use NetworkX or Matplotlib.

Suggested colors:

```text
green: support
red: attack
purple: irrelevance_attack
```

Node border width can represent base score.

## Important

Graph export is optional for training reproduction, but it is important for verifying the interpretability claim.
