# December 1 GitHub Update Summary

During this update period, I made significant progress on my **Chest
X-ray Explainable AI** project and pushed the changes to the GitHub
repository. I completed and uploaded the dataset preparation and
verification modules, including updates to the configuration, dataset
loading, dataset audit, split preparation, and clean re-splitting files.
I also added the model architecture and checkpoint-loading code for
**ResNet50** and **DenseNet121**. The GitHub commit history shows these
updates, including the training execution script and the experiment
configuration and training pipeline.

I also completed the initial controlled training experiments for both
models using the same settings and saved their checkpoints, experiment
configurations, and training histories. The best validation accuracy was
**82.85% for ResNet50** and **85.16% for DenseNet121**. I uploaded the
training results and experiment records and added a `results.md` file to
document the results. These are preliminary validation results; the
final comparison will be based on evaluating both models on the same
held-out test set. My next steps are to complete test-set evaluation,
compare the models, analyze classification errors, and generate Grad-CAM
visual explanations.
