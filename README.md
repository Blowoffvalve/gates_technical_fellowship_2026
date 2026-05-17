# /dev/color FAQ RAG Chatbot

This is a small command-line RAG chatbot for the Gates R&D Hackathon technical assessment.

The main app is `app.py`. It reads a FAQ corpus from `devcolorfaq.txt`, retrieves the most relevant FAQ entries in memory, sends the user question plus retrieved context to LM Studio using the OpenAI-compatible chat completions API, and repeats until the user exits.

## Requirements

- Python 3
- LM Studio running with the OpenAI-compatible local server enabled
- A chat model loaded in LM Studio
- Python packages:

```bash
pip install requests python-dotenv
```

## Configuration

Create a `.env` file in this folder:

```bash
LM_STUDIO_BASE_URL=http://localhost:1234/v1
LM_STUDIO_MODEL=google/gemma-4-26b-a4b
```

Use the model id shown by your LM Studio local server. You can check available models with:

```bash
curl http://localhost:1234/v1/models
```

The app also reads:

- `system_prompt.txt`: instructions sent as the system message
- `devcolorfaq.txt`: the FAQ corpus used for retrieval

## Run The Main App

Start the interactive chatbot:

```bash
python3 app.py
```

Ask questions at the prompt:

```text
> How can /dev/color help me develop my career?
```

Exit with:

```text
exit
```

or:

```text
quit
```

or:

```text
bye
```

## Optional Flags

Use a different system prompt file:

```bash
python3 app.py --system-prompt-file system_prompt.txt
```

Use a different corpus file:

```bash
python3 app.py --corpus-file devcolorfaq.txt
```

Change how many retrieved FAQ entries are sent to the model:

```bash
python3 app.py --rag-top-k 3
```

## How `app.py` Works

On startup:

1. Loads environment variables from `.env`.
2. Reads `system_prompt.txt`.
3. Reads `devcolorfaq.txt`.
4. Splits the FAQ file into entries separated by blank lines.
5. Tokenizes each entry and stores it in memory.

For each user question:

1. Tokenizes the question.
2. Scores each FAQ entry by word overlap.
3. Selects the top `k` FAQ entries.
4. Builds OpenAI-style chat messages:
   - system prompt
   - retrieved FAQ context
   - user question
5. Sends the request to:

```text
{LM_STUDIO_BASE_URL}/chat/completions
```

6. Prints the assistant response.

## Project Files

- `app.py`: main interactive RAG chatbot
- `system_prompt.txt`: system prompt used by `app.py`
- `devcolorfaq.txt`: FAQ corpus
- `.env`: local LM Studio configuration
- `.env.example`: example environment configuration
- `sample_output.txt`: example output from the assessment questions
- `app_ai_single_shot.py`: older single-shot version that asks one prompt and exits
