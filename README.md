# Synthetic Sidekick

Experiment code is in `pipelines/`; `pipelines/README.md` lists the steps, the scenarios, the
results of the first full run and the next experiments. The run outputs are in `results_vm/`,
and `documents/pipeline_explainer.html` explains each scenario (Results tab: the findings).

The rest of this file describes the earlier loader in `dataloader.py`, which the pipelines don't use.

## Dataset layout (earlier loader)

Give each dataset its own folder. Under real/, group the original images by class. The folder name is the class label.

datasets/
└── demo/
    ├── real/
    │   ├── cat/       (cat photos)
    │   └── dog/       (dog photos)
    └── synthetic/     (optional)
        ├── cat/       (generated cat images)
        └── dog/       (generated dog images)

Use the same class names under synthetic/. The loader splits real images into training and test sets. Set synthetic_data=True to add generated images to training only.

Pass datasets/demo to the loader. To switch datasets, pass the path to another folder with the same layout.
