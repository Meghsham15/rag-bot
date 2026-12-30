# RAG Portfolio Chatbot

The API behind the "Ask" chatbot on [my portfolio](https://meghsham15.github.io/react-portfolio/). It answers questions about my experience and projects using retrieval-augmented generation (RAG), and is told to say so when the answer isn't in its sources.

**Built with:** Node.js, Express 5, LangChain, Gemini, Groq

## How it works

```mermaid
flowchart LR
    A[Resume in Google Docs] --> C[Split into chunks]
    C --> D[Gemini embeddings]
    B[Project facts] --> D
    D --> E[(In-memory vector store)]
    Q[Question] --> R[Find 4 closest chunks]
    E --> R
    R --> G{Gemini quota left?}
    G -->|Yes| H[Gemini]
    G -->|No| I[Groq]
    H --> Z[Answer]
    I --> Z
```

1. On startup, the server downloads my resume as text and splits it into chunks of up to 700 characters.
2. The chunks and the project facts in `knowledge.js` are embedded and kept in memory.
3. For each question, the four closest chunks go to the model along with recent chat history.

## Design decisions

- **Model fallback:** Gemini answers first. If a request to it fails, Groq answers instead. If the Gemini quota runs out, Groq takes over until the quota resets.
- **Remembers the quota limit:** the reset time is saved to a file, so restarting the process doesn't retry a model that is still blocked.
- **Clear errors:** expired keys, used-up quotas and startup each return their own status code and message.
- **In-memory store:** the knowledge base is only a few pages, so a separate vector database isn't needed.

## Run it locally

You need Node.js 20 or later, a Gemini API key and, for the fallback, a Groq API key.

```bash
git clone https://github.com/Meghsham15/rag-bot.git
cd rag-bot
npm install
npm run dev
```

Create a `.env` file before starting:

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Embeddings and the main chat model |
| `GROQ_API_KEY` | No | Turns on the fallback model |
| `GROQ_CHAT_MODEL` | No | Defaults to `openai/gpt-oss-20b` |
| `CORS_ORIGIN` | No | Allowed origins, separated by commas. All origins are allowed if unset |
| `PORT` | No | Defaults to `5000` |

To use your own content, change `RESUME_DOC_ID` and the facts in `knowledge.js`. The Google Doc must be viewable by anyone with the link.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Shows whether the server is up and the chatbot is ready |
| `GET /api/chat/status` | Shows the active model and quota state |
| `POST /api/chat` | Answers a question |

```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Which projects use RAG?", "history": []}'
```

The response includes `reply` and the `provider` that answered. `history` is optional and takes items like `{"role": "user", "text": "..."}`; the last 16 are used.

## Known limits

- Embeddings always use Gemini, so Groq covers chat generation but not a Gemini embedding outage.
- The knowledge base loads only at startup, so resume changes need a restart.
- There is no per-user rate limiting yet.
