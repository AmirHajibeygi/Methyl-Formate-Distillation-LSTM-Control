# LSTM Modeling and Neural Control of a Methyl Formate Distillation Column

This project develops data-driven dynamic models and a neural controller for a methyl formate distillation column. Aspen Plus Dynamics and MATLAB/Simulink are used to generate process data; Python implementations train recurrent models and a controller.

## Workflow

1. Collect dynamic column data by exciting process inputs in the coupled Aspen–Simulink simulation.
2. Train a model for the drum and sump levels and a separate model for other process variables.
3. Evaluate predictions using time-series, scatter, residual, and error-metric plots.
4. Train and evaluate a neural controller using the learned model.

The report describes a change-prediction LSTM for the levels and a bidirectional LSTM for the other variables. The neural controller uses a PI-inspired structure and backpropagation through time. The report notes that persistent offset was not completely eliminated.

## Example results

### Level predictions

![Level predictions over the supplied evaluation timeline](LSTM%20for%20levels%20of%20sump%20and%20drum/full_timeline_predictions_levels_only.png)

This supplied figure compares model predictions with the recorded levels across the evaluation timeline. The corresponding residual and scatter plots are in the same folder.

### Other process variables

![Predictions of other process variables](LSTM%20for%20other%20parameters/full_timeline_predictions.png)

The second model addresses variables other than the two levels. Inspect the associated residual plots and metrics alongside this figure to assess performance.

### Controller evaluation

![Neural-controller evaluation](ANN_Controller/evaluation_results_200_1000.png)

The figure shows a controller evaluation for the scenario used in the project; the reported response should not be assumed to generalize beyond its test conditions.

## Files and setup

| Path | Contents |
| --- | --- |
| `Data Gathering/` | Aspen Dynamics files, MATLAB interface, and Simulink model. |
| `Data.xlsx` | Supplied process data. |
| `LSTM for levels of sump and drum/` | Level-model training code, trained model, scaler, and evaluation figures. |
| `LSTM for other parameters/` | Training code, scaler, evaluation figures, and trained-model parts. |
| `ANN_Controller/` | Neural-controller and evaluation code, trained controller, and figure. |

The Python workflow uses TensorFlow/Keras and other packages imported by the scripts; review each script for its dependencies and local file paths. MATLAB, Simulink, and Aspen Plus Dynamics are needed for the data-gathering workflow.

To reconstruct the larger trained model from its included parts, run from the repository root:

```bash
python "LSTM for other parameters/restore_model.py"
```

The script verifies the reconstructed model against its SHA-256 checksum. The supplied models, code, and results have not been independently rerun during this documentation update.

## Contributors

Amir Hajibeygi and Mobin Vandalvand, Sharif University of Technology. Course instructor: Ramin Bozorgmehry.
