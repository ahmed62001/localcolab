# LocalColab — UI walkthrough

## 1. Start the app

```bash
git clone https://github.com/ahmed62001/localcolab.git
cd localcolab
cp localcolab.env.template .env
docker compose up --build
```

Open `http://127.0.0.1:8765`. The dashboard starts in an idle state; no Colab runtime is allocated automatically.

## 2. Sign in to Colab

Open **Settings → Google Colab authentication** and select **Sign in with Google Colab**. LocalColab launches the official CLI OAuth copy/paste flow. Open the Google authorization page, approve there, then paste only the authorization code into LocalColab. Never enter a Google password, browser cookie, or session token into this app.

## 3. Select one GGUF model

Open **Model & session**. Search Hugging Face or enter a repository ID, then load its files. The recommended **Auto-select quantization** option selects a single GGUF file based on the allocated GPU's available VRAM. You can also select a specific GGUF file yourself. v1 supports public repositories and a single non-sharded GGUF file.

## 4. Start and monitor

Select **Start session**. The page shows GPU allocation, build/restore, model download, server startup and private SSH forwarding progress. Logs and GPU metrics are updated as the operation proceeds. A failed or disconnected session is shown as an error/stale state; Quick restart reuses the last model selection.

Starting a session allocates Google Colab compute. The build and tests included with this source do not allocate any compute.

## 5. Connect a local client

Open **Connection** and copy the Base URL and generated API key into an OpenAI-compatible client. By default the URL uses `http://127.0.0.1:8765/v1`. The key is required on every `/v1/*` request. Rotating the key immediately invalidates the previous one.

## 6. Stop cleanly

Select **Stop session** from the Dashboard. LocalColab closes the SSH forward and asks the official CLI to stop the Colab runtime. The local API key, authentication data and llama.cpp build cache are retained. `docker compose down` stops only the app container; it does not replace the Stop session action.
