# LSTM Modeling and Neural Control of a Methyl Formate Distillation Column

This project uses Aspen Plus Dynamics and MATLAB/Simulink to collect dynamic process data and develops LSTM models and a neural controller for a methyl formate distillation column.

## Contents

- `Data Gathering/`: Aspen simulation, MATLAB and Simulink data collection files.
- `Data.xlsx`: process data.
- `LSTM for levels of sump and drum/`: LSTM training code, model, scaler, and evaluation figures for liquid levels.
- `LSTM for other parameters/`: training code, model, scaler, and evaluation figures for other process variables.
- `ANN_Controller/`: controller and evaluation code, trained model, and results.
- `REPORT_ANN.pdf`: project report.

Authors: Amir Hajibeygi and Mobin Vandalvand. Sharif University of Technology.

The original project files are provided as submitted. Python dependencies include TensorFlow/Keras; MATLAB, Simulink and Aspen are required for the corresponding simulation workflow.
