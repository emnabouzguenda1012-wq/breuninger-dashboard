# Breuninger Retargeting Dashboard

Marketing Analytics final project (ESSEC x CentraleSupelec). Data are simulated.

## Run it on your computer
1. Unzip the folder and open a terminal in it.
2. Install the packages:  `pip install -r requirements.txt`
3. Start the app:  `streamlit run app.py`
   (if it does not work: `python3 -m streamlit run app.py`)

The browser opens at http://localhost:8501. The CSV is already in the folder, nothing to upload.

## Tabs
1. Data explorer: filters and charts, retargeted vs control
2. Prediction models: click and conversion models, AUC, threshold
3. Cannibalisation: extra orders caused by the ads, uplift by segment
4. Profit simulator: targeting rule and profit in euros
