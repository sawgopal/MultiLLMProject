# Multi LLM Response Comparison Portal

A Streamlit application to compare responses from DeepSeek, OpenAI, and Google Gemma/Gemini in parallel.

## Features

- Single prompt input for all models
- Parallel API requests using `ThreadPoolExecutor`
- Side-by-side comparison panels
- Response time display per model
- Token count display when available
- Error handling for partial failures
- Environment-based configuration with `.env`
- Logging to `logs/application.log`

## Project Structure

```
project/
├── app.py
├── deepseek.py
├── openAI.py
├── googleDifussionGemma.py
├── requirements.txt
├── .env.sample
├── README.md
├── logs/
│   └── application.log
└── assets/
```

## Setup

1. Create and activate your Python environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Copy the sample environment file.

```bash
copy .env.sample .env
```

4. Fill in the `.env` values for `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMMA_API_KEY`, and any other settings.

## Run Locally

```bash
streamlit run app.py
```

## Deployment on Render

1. Push your repository to GitHub.
2. Create a new Web Service on Render.
3. Connect your GitHub repository.
4. Set the build command:

```bash
pip install -r requirements.txt
```

5. Set the start command:

```bash
streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

6. Add Render environment variables:

- `OPENAI_API_KEY`
- `OPENAI_URL`
- `OPENAI_MODEL`
- `DEEPSEEK_API_KEY`
- `DEEPSEEK_URL`
- `DEEPSEEK_MODEL`
- `GEMMA_API_KEY`
- `GEMMA_URL`
- `GEMMA_MODEL`

## Troubleshooting

- `ModuleNotFoundError`: ensure `pip install -r requirements.txt` completed.
- `openai` auth error: confirm `.env` values and file is loaded.
- Streamlit not starting: verify the start command and the port setting.
- Empty responses: inspect `logs/application.log` for request details and exceptions.

## Notes

- Keep API keys secure and do not commit `.env`.
- Use `logs/application.log` for diagnostics.
