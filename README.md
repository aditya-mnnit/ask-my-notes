# Ask My Notes

Ask questions about a PDF and see the original passages behind each answer. The project extends the classroom RAG notebook with a Streamlit interface and per-upload retrieval.

## App preview

![Ask My Notes interface showing the PDF uploader on the left and the question form on the right](docs/ask-my-notes-preview.png)

This is the start screen. Upload and index a PDF to enable the question form.

## Run locally

You need **Python 3.12** and a **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey). Copy the HTTPS URL from GitHub's **Code** menu and replace `REPOSITORY_URL` below:

```bash
git clone REPOSITORY_URL ask-my-notes
cd ask-my-notes
```

From that folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your own key. This file is ignored by Git. You can also set the same names as server environment variables.

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
GEMINI_GENERATION_MODEL = "gemini-3.5-flash-lite"
```

Start the app from the repository root:

```bash
python -m streamlit run app.py
```

On Windows PowerShell, if you did not activate the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

## Try it

1. Create a PDF with selectable text, for example by printing a text document to PDF. Include the sentence “Spaced repetition improves recall by reviewing information at increasing intervals.”
2. Upload it and click **Index document**.
3. Ask **How should I space out my reviews?** Open the cited page to verify the answer.
4. Ask a question that the PDF cannot answer. Expect an insufficient-evidence message.
5. Upload a different PDF. The previous result clears, and questions stay disabled until the new PDF is indexed.

## How it works

| Step | Implementation |
| --- | --- |
| Read PDF | pypdf extracts text locally and retains PDF page numbers. Explicit Chapter, Unit, Module, or Appendix headings are carried into later passages until a new heading is found. |
| Build index | Pages become overlapping passages. Gemini creates 768-dimensional vectors. The NumPy index stays in the current Streamlit session. |
| Select context | The question gets an embedding. Cosine similarity ranks by meaning, and word overlap adds a smaller boost for exact terms. The top four passages become the generation context. |
| Generate | Gemini receives the question and selected excerpts as data, with separate system instructions. The backend checks that returned citation IDs belong to those excerpts. |
| Display | The app shows the answer, cited PDF pages, and the exact passages that were sent to generation. |

Look for **Taught in class** comments in `rag.py` and `app.py`. They point to question validation, chunking, tokenization and word overlap, Gemini embeddings, semantic retrieval, prompt building, LLM security, and the form-to-backend call. The notebook used Chroma to index vectors. The PDF app implements the same retrieval step with a small in-memory NumPy index scoped to each browser session.

## Verify locally

From the repository root, run the offline checks with the same Python environment
used for the app:

```bash
python -m unittest discover -s tests -v
```

The tests drive the Streamlit upload and question form using small PDF fixtures.
They replace Gemini with a fake response, so you can run them without an API key.
To verify your live Gemini setup, configure your key and follow **Try it** above.

## Deploy on Streamlit Community Cloud

1. Create an app from this GitHub repository. Select the branch containing the app and set the entry point to `app.py`.
2. In **Advanced settings**, choose Python 3.12 and paste the same TOML keys into **Secrets**. Keep the local secrets file out of Git.
3. Deploy and repeat the checks above on the deployed URL. The hosted app's requests use the configured Gemini project's quota.

## Limits and data handling

- One PDF per browser session, up to 15 MB, 150 pages, and 600 passages. Replacing the upload clears the current question and index. The app does not write uploads to disk.
- Text extraction requires selectable text. Image-only PDFs need OCR first. Tables, columns, and headings may extract out of order. Page citations use the PDF file's 1-based page position.
- Indexing sends extracted text to Gemini for embeddings. Question answering sends the question and only the selected passages to the generation model. The original PDF file is not sent to Gemini.
- A valid citation ID proves the passage was selected. Read the passage to verify it supports the answer. This classroom app uses server-wide provider credentials and has no per-user quota.
