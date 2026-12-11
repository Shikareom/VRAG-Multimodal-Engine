# Run VRAG on GitHub Codespaces

This is a temporary live Python environment, not a GitHub Pages site. The original application, ingestion and retrieval logic are unchanged.

[Open this repository in Codespaces](https://github.com/codespaces/new?repo=1106211187)

1. Create a codespace from the main branch. Prefer a 4-core/16 GB or larger machine if available within your budget. Standard CPU machines may be slow.
2. Wait for the post-creation setup to finish. It installs Python dependencies, CPU PyTorch, FFmpeg and Ollama. If it fails, inspect the terminal output, fix the reported issue, and retry with `bash scripts/setup-codespace.sh`.
3. In the Codespaces terminal run `bash scripts/start-vrag.sh`. The first run downloads Llama 3 and Moondream. Whisper and the sentence embedding model are downloaded when first used.
4. In **Ports**, open the forwarded port **8501** in your browser. Keep its visibility private for screen-sharing.
5. Upload a short MP4 with audible speech and visible objects, select **Initialize Analysis**, then ask a question and use the returned timestamp. Use one video per session; reload/restart for a fresh video.
6. Stop your codespace when finished to conserve compute quota. Check GitHub's billing and storage usage; delete the codespace when no longer needed.

## Interview architecture

Video -> MoviePy audio extraction -> Whisper base transcription
Video -> OpenCV frame sampling every 10 seconds -> Moondream captions
Both -> timestamped JSON -> all-MiniLM-L6-v2 embeddings -> ChromaDB
Question -> top-3 retrieval -> top-1 context -> Llama 3 -> answer + timestamp

The app currently prompts Llama 3 with only the highest-ranked retrieved chunk. It uses a fixed shared data path and collection, so treat it as a single-user prototype, not a public multi-user service. Use a video with an audio track; silent videos are not handled by the current ingestion code. First-run downloads and CPU inference can take time. Verify the full workflow on your own clip before the interview.

No API key is needed for the local Ollama models. The first run needs internet connectivity for dependencies and model weights. Codespaces configuration has not been end-to-end runtime tested.
