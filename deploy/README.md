# Hosted CollegeDimag

The Docker image runs Streamlit, a local Ollama server, and PDFLaTeX. Its first
startup downloads EmbeddingGemma and Gemma 3 4B. Expect roughly 4 GB of model
weights. Provision persistent storage at `/var/lib/collegedimag` so documents,
indexes, and models survive replacement of a container. Start with at least
8 GB of RAM for a small CPU pilot, then measure memory and response latency.
GPU hosting can improve generation speed.

Set `COLLEGEDIMAG_PASSWORD` as a hosting secret before starting. The container
refuses to start without it. Everyone using that password shares the same
subjects and documents. Use this deployment for a trusted study group. Individual
accounts and separate workspaces require further work before open registration.
The app uses the host's `PORT` variable, or port 8501 by default. Use the provider's
HTTPS URL on desktop or mobile. The health path is `/_stcore/health`.

The image installs the app from pyproject.toml. The Mac environment's frozen
requirements include unrelated packages and are not used by the container.
Model downloads happen after the web process starts, so the interface reports
that models are unavailable until both downloads finish. A failed download can
be resumed by restarting the service. Runtime data and personal course PDFs
are excluded from the image and the GitHub repository.

A Docker engine is unavailable in the development environment. The Python test
suite and startup script syntax were checked locally. The image still needs a
real container build and hosted inference check before deployment is verified.
Cloudflare Workers cannot host this Python/Ollama container. Render or another
container host with adequate memory and a persistent volume is required.
