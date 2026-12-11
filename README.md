# RAG AI Tutor

The Google Colab prototype explains a topic from a study document through two worked examples, then runs a three-level viva. Each level has three multiple-choice and two one-word questions. A score of 4/5 or 5/5 passes the level and makes the next one available. Each answer gets an explanation and a source citation.

## Run in Colab

1. Upload `AI_Tutor_Colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Save your [Gemini API key](https://aistudio.google.com/apikey) as the Colab secret `GEMINI_API_KEY` and grant the notebook access.
3. Run the cells in order. Upload `tutor.py` when prompted, then upload one PDF, DOC, DOCX, or PPTX. Export a Google Doc as DOCX. To run the included binary search lesson, set `USE_SAMPLE_DOCUMENT = True` in the upload cell.
4. Enter a topic, read the lesson, and run the viva cell. Rerun the viva cell for the next level or another attempt.

### Open from GitHub

After pushing this project, open **File → Open notebook → GitHub** in Colab. Paste the repository URL, select the branch, and open `AI_Tutor_Colab.ipynb`. The setup cell still needs the accompanying `tutor.py` in the Colab runtime, so upload it from your local checkout when prompted. [Google Colab](https://colab.research.google.com/)

## How it works

- TensorFlow's pretrained Universal Sentence Encoder runs inside Colab. PostgreSQL with pgvector ranks passages by cosine similarity. Citations point to PDF pages, Word body items, or PowerPoint slides. The parser extracts document text and tables, with English OCR for image-only PDF pages.
- Gemini 3.5 Flash-Lite receives the retrieved passages and generates structured, cited lessons and questions. If a lesson identifies a gap, the notebook can supplement it using Google Search grounding. The viva assesses the material supported by the upload.
- The notebook starts its own PostgreSQL instance. A `TUTOR_DATABASE_URL` secret can point to another PostgreSQL database with pgvector. Progress is held in the current study session and resets when a new one starts or the runtime ends.

Model and API details are available in the [Universal Sentence Encoder tutorial](https://www.tensorflow.org/hub/tutorials/semantic_similarity_with_tf_hub_universal_encoder), [Gemini model documentation](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite), and [Gemini Search grounding documentation](https://aistudio.google.com/docs/google-search).
