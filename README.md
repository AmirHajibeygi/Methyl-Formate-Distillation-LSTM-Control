# Data-Driven Modeling and Neural Control of a Methyl Formate Distillation Column

**DYNAMIC MODELING · NEURAL CONTROL**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="ANN_Controller/evaluation_results_200_1000.png" alt="Reported neural-controller evaluation for simulated distillation." width="680">

<sub>Reported neural-controller evaluation for simulated distillation.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | Can recurrent neural models represent column dynamics and support temperature control? |
| **Method** | Collect simulated process trajectories, train LSTM models and train a controller through a learned plant model. |
| **Result and scope** | The repository includes predictions and controller figures; surrogate-based performance needs independent closed-loop validation. |

**Contents:** [Project objective](#project-objective) · [Process, data, and variables](#process-data-and-variables) · [Dynamic model 1: drum and sump levels](#dynamic-model-1-drum-and-sump-levels) · [Dynamic model 2: temperatures, composition, and pressure](#dynamic-model-2-temperatures-composition-and-pressure) · [Neural controller trained through the LSTM](#neural-controller-trained-through-the-lstm) · [Repository guide](#repository-guide) · [Reproducing the workflow](#reproducing-the-workflow) · [Scope and limitations](#scope-and-limitations)

**Related projects:** [cuckoo optimization for distillation](https://github.com/AmirHajibeygi/Cuckoo-Optimization-Neural-Distillation-Control) · [distillation process control](https://github.com/AmirHajibeygi/Control-Process-Simulation)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

## Project objective

A distillation column is a dynamic, interacting process: a change in a feed, valve, reflux, condenser duty, or reboiler duty can affect several measured variables over time. This project develops recurrent neural models for those responses and then uses a learned model to train a temperature controller. Its purpose is to investigate data-driven dynamic modeling and control, using data obtained from a simulated process.

The project has three connected stages:

1. Simulate the methyl formate separation column in Aspen Plus Dynamics, couple it to MATLAB/Simulink, and collect trajectories under changing inputs.
2. Train separate LSTM models for the reflux-drum and sump levels and for the other measured column outputs.
3. Use the second LSTM as a fixed differentiable plant model to train a neural controller for top and bottom temperatures.

These are simulation-based results. The plots and conclusions are not evidence of validation on an actual column.

## Process, data, and variables

The supplied workbook contains time series collected from the dynamic simulation. The other-variables training script selects nine inputs and four outputs:

| Category | Variables used by the script |
| --- | --- |
| Manipulated and feed inputs | Top and bottom product valve positions; feed temperature; condenser and reboiler duties; reflux rate; methanol, methyl formate, and hydrogen feed rates. |
| Other measured outputs | Top temperature, bottom temperature, top methyl-formate mass fraction, and top pressure. |
| Level-model outputs | Reflux-drum and sump levels, selected separately by column position in the workbook. |

The plant is multivariable: for example, both heat duties can influence the column temperature profile. A single measured point does not encode the whole dynamic state, so the recurrent networks use a sequence of earlier samples as their input. The supplied models are empirical approximations; they inherit the operating range and excitation present in the generated data.

## Dynamic model 1: drum and sump levels

`Level_train.py` reads the workbook sheets, removes empty columns and incomplete rows, median-filters the two level signals, and concatenates the sheets. It uses nine input variables and builds windows of **250 samples**. The target is the change in each level between adjacent samples, rather than its absolute value.

The supplied training architecture is two LSTM layers with 128 and 64 units, dropout, a 32-unit ReLU layer, and a two-output layer. The script uses an initial chronological 70%/15%/15% train/validation/test division, standardization fitted on the training portion, Adam, mean-squared-error loss, early stopping, and learning-rate reduction. These are the defaults in the script, not independently verified optimal settings.

![Level predictions](LSTM%20for%20levels%20of%20sump%20and%20drum/full_timeline_predictions_levels_only.png)

*Supplied level-model evaluation. Use the residual, scatter, and error-metric plots in the same folder to see where predictions depart from the data.*

### Important inference detail

The level network is trained on differences between **standardized** target values. To obtain an absolute next level, the predicted standardized increment must be converted using the target scale and added to the current measured level. The supplied `predict_next_levels` helper has an unfinished delta branch and its inverse-transform treatment should be checked before using it as a complete recursive predictor. Do not assume the helper already performs that integration.

## Dynamic model 2: temperatures, composition, and pressure

`train_LSTM.py` selects nine inputs and four outputs, uses **150-sample** windows of all 13 variables, and predicts the next four output values. The configured network has bidirectional LSTM layers with 256 and 128 units, dropout, a 32-unit dense layer, and four output neurons. Its defaults use Huber loss, Adam, up to 45 epochs, and a chronological 70%/15%/15% split.

“Bidirectional” describes how the network processes a **known historical window** in both directions. It does not by itself give the model access to future measurements beyond the prediction time. During a multi-step rollout, however, future outputs are not measured and must be supplied by the model or another source; such closed-loop rollout performance must be evaluated separately from predictions based on observed histories.

![Predictions of other column variables](LSTM%20for%20other%20parameters/full_timeline_predictions.png)

*Supplied prediction plot for the four other outputs. The figure illustrates the test shown; it does not establish accuracy outside the sampled operating range.*

The scripts stack sheets before making sequences. Unless boundaries are handled separately, windows may cross from one trajectory into another; a more rigorous evaluation should split by trajectory first and generate windows within each trajectory. Report MAE, RMSE, residual behavior, and multi-step rollout error on untouched trajectories in addition to one-step plots.

## Neural controller trained through the LSTM

The controller script loads the four-output LSTM and its scaler, freezes its weights, and uses it as a differentiable surrogate. The controller receives top and bottom setpoints, measured/predicted temperatures, normalized errors, accumulated errors, and previous actions. Its neural network has hidden layers of 64, 64, and 32 units and two bounded outputs mapped to condenser and reboiler duties.

For each simulated episode, the controller selects duties, the LSTM predicts the next output, and this result is fed back into the input history. The controller is optimized by backpropagation through this unrolled sequence. Its loss combines temperature tracking error with penalties on accumulated error, change in raw action, and action magnitude. The supplied script also applies bounded duties, rate limiting, integral clipping, and an anti-windup condition. Duty bounds and setpoint ranges are derived from data percentiles, not independently established equipment limits.

![Neural-controller evaluation](ANN_Controller/evaluation_results_200_1000.png)

*Supplied controller evaluation for the displayed test. The report notes that persistent offset was not completely eliminated. The result is a rollout through the learned surrogate, so it is not the same as closed-loop validation against Aspen Dynamics or an experiment.*

## Repository guide

| Path | Purpose |
| --- | --- |
| `Data.xlsx` | Supplied process trajectories. |
| `Data Gathering/` | Aspen Dynamics files, Simulink model, and MATLAB interface. |
| `LSTM for levels of sump and drum/Level_train.py` | Level-model data preparation, training, and evaluation. |
| `LSTM for other parameters/train_LSTM.py` | Four-output LSTM training and evaluation. |
| `ANN_Controller/ANN_controller.py` | Neural-controller training through the frozen surrogate. |
| `ANN_Controller/test_evaluation.py` | Controller evaluation script. |
| Model, scaler, and image files | Supplied trained artifacts and project plots. |

## Reproducing the workflow

The Python files import TensorFlow/Keras, NumPy, pandas, Matplotlib, SciPy, scikit-learn, joblib, and, for the other-variable plots, seaborn. Excel access requires an appropriate engine such as openpyxl. The data-gathering simulation also requires MATLAB, Simulink, and a compatible Aspen Plus Dynamics installation and interface.

The scripts use relative filenames, including `Data.xlsx`, the model, and the scaler. Run them with a working directory containing the files they expect, or adjust the paths explicitly. Check sheet names, feature order, units, and scaler/model compatibility before training or evaluation. For the larger four-output model, first reconstruct the supplied model from its parts:

```bash
python "LSTM for other parameters/restore_model.py"
```

The reconstruction script checks the model's SHA-256 hash. The default training script writes `lstm_model_enhanced.keras`, whereas the controller expects `lstm_model_others.keras`; do not assume these names refer to identical model versions without checking. Running training can take substantial time and may overwrite generated outputs.

## Scope and limitations

- The data and figures are from the supplied project; the simulations and numerical results were not independently reproduced for this documentation.
- Splitting after concatenating sheets can allow a sequence to span two trajectories. Use trajectory-level splits and independent initial conditions for a stronger test.
- The level-model delta conversion and integration require attention before deployment.
- Surrogate-based controller training does not guarantee physical safety or robustness; test constraints and closed-loop behavior against an independent simulator before considering a real process.

**Contributors:** Amir Hajibeygi and Mobin Vandalvand, Sharif University of Technology. Course instructor: Ramin Bozorgmehry.
