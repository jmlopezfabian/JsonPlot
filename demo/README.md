# JsonPlot demo

A Streamlit app to try [JsonPlot](https://github.com/jmlopezfabian/JsonPlot) in the browser.
It works without an API key (prepared contracts and an editor). With the visitor's own key,
Anthropic, Gemini (which has a free tier) or an OpenAI-compatible endpoint (OpenAI, OpenRouter,
Groq) writes the contract.

## Deploy on Streamlit Community Cloud

1. Merge this folder into `main`.
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose **Create app**, then
   **Deploy a public app from GitHub**.
3. Repository `jmlopezfabian/JsonPlot`, branch `main`, main file path `demo/app.py`.
4. Under **Advanced settings** choose Python 3.12. Leave **Secrets** empty: the app uses only
   the key each visitor types.
5. **Deploy**. Then open the app and check that the sample chart draws.

Community Cloud installs `demo/requirements.txt`, because a dependency file next to the
entrypoint wins over the ones at the root. It installs JsonPlot from PyPI, so the app changes
with a new release only when the version there is raised.

## Run and test locally

From the repository root:

```bash
uv venv /tmp/jsonplot-demo --python 3.12
uv pip install --python /tmp/jsonplot-demo/bin/python -r demo/requirements.txt pytest
/tmp/jsonplot-demo/bin/streamlit run demo/app.py
/tmp/jsonplot-demo/bin/python -m pytest demo -c /dev/null
```

The tests use fake model clients and need no key or network.

## What the server does with what it gets

- A key lives in the session's memory. The app does not log, cache or write it, and error
  messages are fixed sentences that never quote the provider.
- A model receives the question, the output of `jp.contract(df)` (column names and types,
  counts, ranges and up to 3 example values per text column) and, when repairing, the
  validation errors. The app shows the prompt.
- Uploads are limited to 2 MB, 20,000 rows and 40 columns, and stay in memory.
- A contract's `output` settings are dropped, so it cannot write a file, and `figsize` is
  bounded.
- OpenAI-style requests go only to the hosts listed in `demo_core.py`.
