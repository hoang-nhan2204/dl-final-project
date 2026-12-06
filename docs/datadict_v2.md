# Power Consumption of Tetouan City — Data Dictionary v2

The dataset records electricity load for three distribution networks in
Tetouan, Morocco, along with weather measurements. The project CSV has
**52,416 rows and nine columns**, recorded **every 10 minutes** from
**January 1, 2017 at 00:00** through **December 30, 2017 at 23:50**.
The data checks found no duplicate rows, duplicate timestamps, or missing values.

- **Data file** [Tetuan City power consumption.csv](data/Tetuan%20City%20power%20consumption.csv)
- **Source** Abdulwahed Salam and Abdelaaziz El Hibaoui (2018),
  [Power Consumption of Tetouan City — UCI](https://doi.org/10.24432/C5B034).
- **License** CC BY 4.0.

| CSV variable | Description | Unit | Role in Task 2 |
|---|---|---|---|
| `DateTime` | Observation timestamp in month/day/year and hour:minute format | Date and time | Sorting, splitting, and forecast alignment |
| `Temperature` | Air temperature in Tetouan | °C | Input |
| `Humidity` | Relative humidity in Tetouan | % | Input |
| `Wind Speed` | Wind speed | m/s | Input |
| `general diffuse flows` | General diffuse radiation measurement | W/m² | Input |
| `diffuse flows` | Diffuse radiation measurement | W/m² | Input |
| `Zone 1 Power Consumption` | Zone 1 distribution network load | Original CSV scale | Input and target |
| `Zone 2  Power Consumption` | Zone 2 distribution network load | Original CSV scale | Dataset description only |
| `Zone 3  Power Consumption` | Zone 3 distribution network load | Original CSV scale | Dataset description only |

## Task 2 Configuration

- **Target** Forecast Zone 1 Power Consumption from t+1 through t+5, which is
  10–50 minutes after the last input observation.
- **Inputs** Both models use the same 12 historical time steps for Zone 1 load,
  temperature, humidity, wind speed, general diffuse flows, and diffuse flows.
  Each sample has shape (12, 6).
- **Data split** Use 70% for training, 15% for validation, and 15% for testing,
  in chronological order.
- **Standardization** Fit StandardScaler on the training set. Use a separate
  target scaler to return forecasts and test targets to the original scale.
- **Baselines** Use the most recent value (Persistence) or the value at the
  same time on the previous day.
- **Training** Use a SimpleRNN with 64 units and tanh activation, Adam, MSE,
  up to 20 epochs, and a batch size of 128. Restore the best weights based on
  validation loss. The attention model concatenates the attention output with
  the decoder output before prediction.
- **Evaluation** Report R², NSE, MAE, and RMSE across the full test set and
  separately for each forecast step.

Open [Task2_Encoder_Decoder_v2.ipynb](Task2_Encoder_Decoder_v2.ipynb) from the
project root and select **Run All**. The kernel needs IPython, NumPy, pandas,
Matplotlib, scikit-learn, and TensorFlow.
