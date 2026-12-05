# E-Commerce Purchase Prediction

A local Gradio application that estimates whether an e-commerce visitor session will result in a purchase. It uses a saved Random Forest model bundle and includes both a standalone Python app and a Jupyter notebook version.

## Project structure

```text
Data mining project/
├── Ecommerce_Local_Gradio_App.py
├── Ecommerce_Local_Gradio_App.ipynb
├── requirements.txt
└── models/
    └── model_bundle.joblib
```

Both app versions load the model bundle from `models/model_bundle.joblib` when it is present. If it is absent, they download `model_bundle.joblib` from the configured Hugging Face model repository. The bundle contains the trained model, fitted scaler, feature metadata, category options, and default input values.

## Requirements

- Python with a version supported by the packages in `requirements.txt`
- The model bundle at `models/model_bundle.joblib`

Install the project dependencies from the project directory:

```powershell
python -m pip install -r requirements.txt
```

If you use a virtual environment, activate it before installing packages and launching the app.

## Run the standalone application

From the project directory, run:

```powershell
python Ecommerce_Local_Gradio_App.py
```

The app starts on your computer and prints its local URL in the terminal. Open that URL in a browser. Gradio selects an available port automatically; the app does not create a public share link.

## Run the notebook

1. Open `Ecommerce_Local_Gradio_App.ipynb` in Jupyter or VS Code.
2. Select the Python environment where the dependencies are installed.
3. Set the notebook working directory to the project directory.
4. Run the cells from top to bottom.

The notebook includes a package-installation cell, but installing `requirements.txt` first is recommended so the notebook and standalone app use the same dependencies.

## Model bundle

The app first checks for this local file:

```text
models/model_bundle.joblib
```

If the local file is missing, the app downloads the bundle from `Foozer/ecommerce-purchase-model` using `huggingface_hub`. For private repositories, authenticate with Hugging Face before starting the app. Alternatively, export the bundle from the original model-training environment and place it in `models`. The bundle must include the model, scaler, ordered features, numeric columns, month and visitor-type categories, and feature defaults. Only load a joblib model from a repository you trust.

The saved model was exported with scikit-learn 1.6.1. Loading it with a different scikit-learn version may display a compatibility warning; `joblib` models are not guaranteed to be compatible across versions. For the best compatibility, use the exporter’s scikit-learn version or retrain and export the model with the version used by this project.

## Using the predictor

Enter the session values in the generated controls and submit the form to see:

- The model's predicted outcome
- Estimated purchase and no-purchase probabilities
- A chart comparing those probabilities

These are model estimates, not guarantees. They do not establish that changing a session attribute will cause a purchase.

## Troubleshooting

- **Model bundle not found:** confirm `models/model_bundle.joblib` exists and is readable.
- **Package import error:** install the dependencies in the Python environment selected by your terminal, Jupyter kernel, or VS Code.
- **Port or launch issue:** check the local URL printed by Gradio. It chooses an available port automatically.
- **Scikit-learn compatibility warning:** use the version recorded in the model bundle's training/export environment, or retrain and export the bundle with the active version.

## Deploy to Railway

The repository includes `Dockerfile`, `railway.json`, and `Procfile` deployment configuration.

1. Push this project to a GitHub repository.
2. In Railway, create a new project and select **Deploy from GitHub repo**.
3. Select the repository and deploy the project.
4. Railway provides the `PORT` environment variable automatically.
5. The app binds to `0.0.0.0` when `PORT` is set and must start with the included Python entrypoint.

The Docker build uses Python 3.13 and installs scikit-learn 1.6.1, matching the bundled model. To expose a public URL, open **Settings > Networking** in the Railway service and generate a domain.

### Fixing the Gradio startup-events 500 error

The application disables Gradio SSR mode and binds to Railway's `PORT` on `0.0.0.0`. This prevents the internal `http://localhost:<port>/gradio_api/startup-events` check from being routed through a proxy or Node front-end.

After redeploying, set `PORT` automatically by Railway and do not hardcode port `8080` or port `7860` in the Railway service variables. If the error remains:

1. Open Railway deployment logs and verify the app prints `Running on` at `0.0.0.0:<PORT>`.
2. Generate or regenerate the public Railway domain.
3. Redeploy without cached Docker layers.

## Notes

This project runs the prediction interface; it does not train the model. The notebook also notes that the original training workflow may have data-leakage issues. Retrain with leakage-safe preprocessing and evaluation before using its metrics as final coursework results.
