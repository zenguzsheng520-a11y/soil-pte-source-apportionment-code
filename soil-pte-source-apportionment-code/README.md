# Soil PTE source-apportionment code

Analysis code accompanying the manuscript **“Spatial patterns, source apportionment, and environmental correlates of soil potentially toxic elements in an arid high-altitude mining area.”**

The repository contains the code used for:

1. self-organizing map (SOM) pattern identification;
2. robust source apportionment using **Huber-APCS–MLR**; and
3. spatial out-of-fold LightGBM evaluation and SHAP association analysis.

## Repository contents

```text
scripts/
  som/                 SOM training, grid assessment and pattern classification
  huber_apcs_mlr/      five-factor Huber-APCS–MLR fitting, projection and audit
  lightgbm_shap/       data integration, spatial OOF evaluation and SHAP analysis
```

## Data availability

This is a **code-only release**. Research data, sample coordinates, model outputs, figures and manuscript files are not included. The scripts therefore do not run without the input data described in the manuscript and Supplementary Information.

## Methodological scope

- SOM is used for multielement pattern identification and is not interpreted as direct source apportionment.
- The final robust receptor-model branch is consistently described as **Huber-APCS–MLR**.
- LightGBM–SHAP results describe predictive associations. SHAP values are not interpreted as causal effects.
- Spatial out-of-fold performance is used to grade the strength of environmental-association interpretations.

## Software environment

The main Python dependencies are listed in `requirements.txt`. The manuscript reports Python 3.14.6, LightGBM 4.6.0 and SHAP 0.52.0 for the final analysis.

## Use

The source files preserve the validated analysis logic and expected input schemas used in the study. Before reuse, configure the relative input and output paths for your local directory structure. Some filenames in the original workflow use Chinese names; UTF-8-capable filesystems and terminals are recommended.

## Citation

Citation metadata are provided in `CITATION.cff`. Please also cite the associated article when its bibliographic details become available.

## License

The code is released under the MIT License. This license applies only to the code in this repository and does not grant rights to any research data or third-party datasets.
