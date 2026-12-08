# Project context

Portfolio project: a multilingual (Spanish, Japanese, English) customer support AI agent for a fictional online store. The owner is learning, so the goal is understanding as much as a working result.

The text agent (phases 0-5) and the voice channel (phases 6-11) are finished. The voice channel was merged into `main` on 2026-10-07 at the owner's request (Pull Request #1, from the `voice` branch). ElevenLabs was added as an optional voice and recogniser on 2026-11-13 (Pull Request #4).

## Voice channel goal

voice -> STT (speech-to-text) -> existing agent -> TTS (text-to-speech) -> audio, in Spanish, Japanese and English. The brain (tools, policies, tool-use loop) is **not duplicated**: voice is one more interface around the same `SupportAgent`, selected through a `Channel` (see Conventions).

## Hard constraints

- Python 3.10+.
- Claude API through the official `anthropic` SDK, with tool use.
- **No agent frameworks** (LangChain, etc.). The agent loop is written by hand: model decides -> tool runs -> result is returned to the model -> repeat until it answers. The loop must have an iteration limit.
- The model name comes from `ANTHROPIC_MODEL` in `.env`. Never hardcode it.
- The API key lives only in `.env`, which is git-ignored. Never commit it, print it or copy it elsewhere.
- Simulated data in SQLite. Interfaces: a CLI text chat, and a push-to-talk voice mode in the terminal that must work on Windows.
- All API keys (Anthropic and any STT/TTS provider) live only in `.env`. When a new variable is added, update `.env.example` in the same commit.
- **Treat this repository as public.** Never commit secrets, conversation logs, the database, recordings of a real person, real customer data, or details of the owner's machine, accounts or network: say "an antivirus", not which one. Before committing, check `git config user.email`: commits must use the owner's GitHub `noreply` address (set in this checkout's local git config), never a personal email. History is public too, so removing something later does not unpublish it.
- **The voice channel must cost nothing** (owner's decision, 2026-10-06): only free STT/TTS providers that need no payment method. Never add a paid provider or a paid tier. If one of the three languages does not work well in voice with free providers, it may be skipped for now: tell the owner instead of paying for a fix. The Claude API calls of the agent itself are the only paid part and already existed.
- Tools return clear error results (order not found, email mismatch, outside policy) instead of raising.
- Every conversation is saved as structured JSON (messages, tool calls, arguments, results, token usage, latency). An eval system will be built on these logs later, so keep them stable and machine-readable.

## Language

- Code, comments, commit messages and README: **English**.
- Explanations to the project owner: **Spanish**, simple, with analogies.

## Workflow

Work phase by phase. At the end of each phase:

1. Run the tests.
2. Commit with a clear message in English.
3. Push.
4. Explain to the owner what was done and why, in simple Spanish with analogies.
5. **Stop and wait for approval** before starting the next phase.

Also:

- Small, frequent commits inside each phase.
- If something is ambiguous, ask instead of assuming.
- At the end of each phase, update this file (these rules, the voice goal, phases done, next phase) so the work can continue in a new session without losing context.
- New work goes on its own branch, created from `main`, and reaches `main` through a Pull Request (`gh pr create`). Merging is the owner's decision: never merge a Pull Request or push to `main` unless the owner asks for it, as they did for the voice channel.

## Phases

Phases 0-5 (text agent), phases 6-11 (voice channel) and the ElevenLabs option are complete. **In progress: RAG on branch `rag`** (see below); phases RAG-1 to RAG-3 are done, RAG-4 (Cloud Run deploy) is next and waits for the owner's approval. The eval system built on the conversation logs is still planned for after that.

### RAG and Cloud Run (branch `rag`, started 2026-12-06)

Goal: a `search_help_center` tool backed by embeddings and a local vector index, measured with retrieval evals, then a Cloud Run deploy.

- RAG-0 (done): plan. RAG-1 (done): research. RAG-2: local pipeline. RAG-3: evals (hit@k, MRR). RAG-4: Cloud Run deploy. RAG-5: README and Pull Request. Stop for approval after each.
- Owner's decisions: target $0 on Google Cloud (a billing account is allowed; set a budget alert before the first deploy; Cloud Run with min-instances=0; no hourly-billed services such as Vertex Vector Search, Cloud SQL or AlloyDB; ask before anything that may cost money). Help-center corpus in Spanish, Japanese and English, plus an English-only index to compare cross-lingual retrieval with the same eval questions. The text and voice system prompts may change (when to search, how to cite); show the exact diff before committing, since `system_prompt_sha256` will change.
- Assumed in the plan: the Cloud Run endpoint stays private (IAM); citations are shown in the text chat but not read aloud; retrieval details go in the existing `tool_calls[].result` (new fields only).
- **Chosen in RAG-1:** `gemini-embedding-001` through the Gemini API (free tier to start; $0.15 per million input tokens when paid; 3072 dimensions by default, reducible with `output_dimensionality`; `task_type` `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) and `sqlite-vec` (SQLite extension, one file, no server). Local `multilingual-e5-small` (118M parameters) as a comparison and free fallback. Ruled out: `gemini-embedding-2` (no `task_type`), Vertex `text-multilingual-embedding-002` (no free tier), ChromaDB / FAISS / LanceDB (more dependencies, no gain for a corpus this small).
- Not verified yet on official pages: the Gemini API free-tier limits for embeddings and the Cloud Run free quotas for the chosen region. Check them before quoting any number. Cloud Run disks are not persistent, so the index must ship inside the image.
- **RAG-2 (done, 2026-12-06):** 8 articles x 3 languages in `help_center/`, 69 sections indexed with 768-dimension vectors (cosine distance). `search_help_center(query)` returns the top 3 sections with a score; it is sent to the model only when `data/help_center.db` exists, so the scenario runners (which build `SupportAgent` without a help center) behave as before. The Gemini key should come from a project without billing, so the free tier applies; the deploy of RAG-4 should use a separate project. The prompt change (new "Help center" section; text cites "Source: <title>", voice does not) was approved by the owner and committed.
  - Live check: Spanish and Japanese chats searched, answered from the right article, cited it, said "I don't have that information" for an uncovered question (gift cards), and did not search for an order question (asked for the email first).
  - Findings for RAG-3: with all three languages in one index, the top 3 is often the same section in three languages, wasting two of the three slots (consider filtering by language or keeping one result per article). An uncovered question scored about 0.6 against about 0.7 for covered ones: too close for a fixed score threshold, so the model decides relevance for now. The local `multilingual-e5-small` comparison was moved to RAG-3 (it brings PyTorch, several hundred MB).
- **RAG-3 (done, 2026-12-07):** `evals/retrieval_questions.json` (16 answerable questions plus 2 with no answer, each in es/ja/en = 54) and `python -m support_agent.eval_retrieval` (in-memory index per variant; `logs/retrieval_evals/<run>/summary.json`). Metrics at article level over the 48 answerable questions; one run each, 2026-12-08 UTC:

  | variant | tool@3 | hit@1 | hit@3 | MRR |
  |---|---|---|---|---|
  | gemini-embedding-001, es+ja+en index | 1.000 | 0.979 | 1.000 | 0.986 |
  | gemini-embedding-001, English-only index | 1.000 | 1.000 | 1.000 | 1.000 |
  | multilingual-e5-small (local CPU), es+ja+en index | 0.938 | 0.729 | 0.938 | 0.843 |
  | multilingual-e5-small, English-only index | 0.896 | 0.750 | 0.896 | 0.842 |

  - Gemini's only miss: `payment_double` in Japanese ranked 3rd (still inside the tool's 3 sections). Cross-lingual search works: Spanish and Japanese questions against English-only articles scored 1.0 with Gemini.
  - The repeated-language concern from RAG-2 did not cost anything measurable with Gemini (tool@3 = 1.0), so the tool was left unchanged.
  - Top score, answerable vs unanswerable: Gemini 0.636-0.781 vs 0.586-0.643; e5-small 0.788-0.907 vs 0.793-0.823. The ranges overlap for both, so a fixed threshold would wrongly reject or accept questions: the model keeps deciding relevance.
  - Limits of this measurement: 8 articles and 16 question types is small and Gemini is at the ceiling, so the set cannot separate the two Gemini variants; a harder set (more articles, overlapping topics) would. Questions were written by the same author as the articles.
  - Free tier, measured from a 429 answer: 100 embedded texts per minute, counted per text, not per request. Bulk jobs (`build_index`, evals) pace themselves at 90 a minute and wait out a 429 or a network error (up to 3 tries); the live tool never waits. A full Gemini eval run takes several minutes because of this. `--no-gemini --local-model NAME` runs only a local model (`pip install -r requirements-eval.txt`; the model downloads to the Hugging Face cache, about 470 MB for e5-small).

### Text agent

0. Repo setup (done)
1. (done) SQLite data (~20 customers, ~50 orders; statuses `processing`, `shipped`, `delivered`, `cancelled`) and tools, each with tests:
   - `get_order_status(order_id, email)`
   - `update_shipping_address(order_id, email, new_address)` — only if the order has not shipped
   - `request_refund(order_id, email, reason)` — only within 30 days after delivery
   - `create_support_ticket(email, summary)`
   - `escalate_to_human(reason)`
2. (done) Agent loop and system prompt with store policies: verify identity (order number + email) before giving or changing information; always answer in the customer's language; never invent information or promise anything outside policy; escalate to a human if the customer asks, is very upset, or the tools do not cover the case.
3. (done) Interactive CLI and JSON conversation logging.
4. (done) Ten scenario conversations (mixed languages: happy paths, out-of-policy requests, a customer trying to see someone else's order, a customer asking for a human) and a script that runs them and reports what happened.
5. (done) Final README: what it does, Mermaid architecture diagram, how to run, design decisions and trade-offs, known limitations.

### ElevenLabs, optional (merged 2026-11-13, Pull Request #4)

- Owner's decisions: optional with a fallback, not a replacement; edge-tts stays the default; Scribe tried as recogniser; voice "Jessica" (premade, `cgSgspJ2msm6clMCkdW9`) approved by ear. The owner's `.env` uses `TTS_PROVIDER=elevenlabs` and `STT_PROVIDER=groq`.
- Free plan: no card, 10,000 credits a month shared by voice and recogniser; `eleven_flash_v2_5` costs about 0.5 credit per character, Scribe about 330 credits per minute. That is why it is never the default and why edge-tts must keep working as the fallback. Fits the zero-cost rule only while no payment method is added.
- The key was written to `.env` by `npx -y @elevenlabs/cli@latest onboard init` (browser approval). That CLI then wants to install its SDK: not needed, both services are one HTTP call with `httpx2`. Its key has broad scopes.
- Measured (3 spoken scenarios, both sides ElevenLabs, 10 turns): speech-to-text 0.74 s, text-to-speech 0.72 s, total wait 4.78 s average, against 2.10 / 2.45 / 7.39 with Groq and edge-tts. Scribe kept the emails Whisper garbled, so `es_wrong_order_number_then_corrected` passes with it; `ja_address_change` still fails (`ki.tanaka`). With the default providers the 8 of 10 result stands.
- In November 2026 Microsoft started rejecting edge-tts 7.2.8 (HTTP 403); `requirements.txt` now needs 7.3.1. Expect this to happen again.
- All 291 tests pass on `main` since Pull Request #3 froze the tools' clock in `test_each_scenario_starts_from_a_fresh_store` (see Conventions).

### Voice channel (branch `voice`)

6. (done) Separate the brain from the interface: the agent core no longer depends on the channel. The text CLI works exactly as before.
7. (done) Provider research, no code: propose 2-3 STT and 2-3 TTS options, at least one local or free. Comparison table: quality in Spanish/Japanese/English, latency, approximate cost, whether it runs on Windows, ease of integration. Give a recommendation and wait for the owner to choose.
   - STT shortlist: Groq `whisper-large-v3-turbo` (free tier, fastest, OpenAI-compatible API, returns the detected language), OpenAI `gpt-4o-mini-transcribe` / `gpt-transcribe` (paid, no detected language), local `faster-whisper` (free, offline; on this CPU `small` is usable, `large-v3-turbo` is slower than real time).
   - TTS shortlist: OpenAI `gpt-4o-mini-tts` (paid, one voice for all three languages, WAV/PCM output), `edge-tts` (free, unofficial Microsoft endpoint, native neural voice per language, MP3 only), Windows SAPI voices (local, free, robotic; es-MX, en-US and ja-JP are already installed on the owner's machine).
   - **Chosen: Groq free tier for STT + `edge-tts` for TTS**, because the owner wants everything free (OpenAI TTS was ruled out for being paid). Both go behind a small interface so a provider can be swapped from `.env`. Free fallbacks if one of them stops working: local `faster-whisper` for STT, the Windows SAPI voices for TTS.
   - Known risks of the choice: `edge-tts` is unofficial and may break; it needs the language to pick a voice (taken from the STT result); Whisper can misdetect the language of very short clips; an antivirus or proxy that re-signs HTTPS may break new HTTP libraries (fix: trust the operating system's certificate store, never disable verification).
   - The owner's laptop has no NVIDIA GPU, so local models would run on CPU only.
   - Phase 8 needs a `GROQ_API_KEY` in `.env`. The owner creates the Groq account and key (free, no card); never create accounts or type keys for them.
8. (done) Basic voice loop: push-to-talk in the terminal (hold SPACE, speak, release, the agent answers with audio), working on Windows. Voice mode in the system prompt: short, conversational answers, no Markdown or lists, numbers and IDs written so they read well aloud.
   - Verified without a microphone in the three languages (synthesized customer audio -> Groq -> live agent -> edge-tts). The real microphone and key were smoke-tested on the owner's machine but a spoken conversation has to be tried by the owner.
   - Left for later phases on purpose: stage timings in the log (phase 9); confirming order numbers and emails, and spoken handling of silence, noise or an unrecognised language (phase 10). Today silence only prints a message, and an unrecognised language keeps the previous turn's voice.
9. (done) Measure latency: per turn, the log has the time of each stage (STT, LLM including tool calls, TTS, total), and `python -m support_agent.latency_report` prints average and worst case per stage, overall and per language.
   - First real numbers (3 turns, one per language, synthesized customer audio, model and effort from the owner's `.env`): speech-to-text about 1.2 s, agent 5-11 s, text-to-speech 1-3.6 s, total wait 7.5-15.6 s. The agent is by far the largest share. Too few turns to quote as a result: phase 10's audio script will produce a proper sample for the README table of phase 11.
10. (done) Voice-specific problems: the agent says back and confirms order numbers, emails and new addresses before using tools; silence, noise or unintelligible transcripts get a spoken request to repeat with no model call; sound files of every scenario line in `scenarios/audio/` (made with edge-tts) and `python -m support_agent.run_voice_scenarios`, which runs them through the whole pipeline without a microphone.
   - Result of the last full run (2026-10-07, model and effort from the owner's `.env`): **8 of 10 spoken scenarios pass**, the confirmation check passes in all of them. Latency over 27 turns: speech-to-text 2.1 s average / 5.7 s worst, agent 2.8 / 5.5, text-to-speech 2.5 / 5.8, total wait 7.4 / 12.8 (Japanese is the slowest: 8.4 s average). Logs in `logs/voice_scenarios/20261007T030803Z/` on the owner's machine (git-ignored). Use these numbers for the README table of phase 11, or a fresh run.
   - The two failures are the recogniser losing an email, not the agent: `ja_address_change` ("yuki" heard as "き") and `es_wrong_order_number_then_corrected` (the sentence with the email is dropped from the transcript). Both times the agent noticed and asked for the email again, but the scripted customer can only answer "yes". **Owner's decision (2026-10-07): leave them failing**, as documented limitations. Do not reword those spoken lines, change the customer voice or tune the prompt to make them pass. The runner therefore exits with code 1 on a full run; that is expected.
   - `ja_refund_window_expired` can pass without ever calling `request_refund` (the agent keeps confirming the email until the script ends), because its only expectation is `must_not_succeed`. Known weak check.
   - Not verified with a real voice: the silence level (default 200, from a room that measured about 70 and synthetic speech at about 5800). The owner should try it and adjust `VOICE_SILENCE_LEVEL` if their speech is rejected.
11. (done) README and Pull Request: the README has a "Voice channel" section (Mermaid diagram of the voice flow, what changes on a call, handling of audio that was not understood, table of measured latencies, spoken scenarios), voice decisions and trade-offs (providers, why push-to-talk), voice limitations, and "Next steps" (streaming, barge-in, a real phone line, the eval system). The PR from `voice` to `main` was merged on 2026-10-07.
   - README numbers come from real runs: do not replace them with illustrative ones. If the behaviour changes, rerun and update the tables and the example transcript together.

## Commands

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python -m support_agent.seed   # rebuild data/store.db from scratch
pytest
python -m support_agent        # interactive chat against the live API (--reset-db, --quiet)
npx -y @elevenlabs/cli@latest onboard init   # only to get an ElevenLabs key into .env
python -m support_agent --voice   # push-to-talk voice chat: hold SPACE to talk, N new conversation, Q or Esc to leave. Needs a microphone, GROQ_API_KEY and STT_MODEL in .env
python -m support_agent.run_scenarios   # ten scripted conversations against the live API (costs ~$0.12 per full run)
python -m support_agent.build_index   # embed help_center/ into data/help_center.db (needs GEMINI_API_KEY and EMBEDDING_MODEL; rerun after editing an article)
python -m support_agent.eval_retrieval   # retrieval evals (hit@1, hit@3, MRR) for Gemini, all-language and English-only index; add --local-model intfloat/multilingual-e5-small (and --no-gemini) to compare a local model
python -m support_agent.latency_report  # average and worst-case latency per voice stage, from logs/ (or pass log files / folders)
python -m support_agent.run_voice_scenarios   # the ten scenarios as speech, no microphone, live APIs (roughly $0.10-0.15 of Claude per full run; exits 1 because two scenarios are known to fail; --play to listen, --list, --make-audio to regenerate scenarios/audio/)
```

## Layout

- `support_agent/db.py` — SQLite connection and schema
- `support_agent/seed.py` — deterministic simulated data; ORD-1001..ORD-1008 are hand-picked anchor orders with a known state
- `support_agent/tools.py` — the five support tools
- `support_agent/tool_registry.py` — JSON Schema tool definitions sent to the model (`TOOL_DEFINITIONS` plus `HELP_CENTER_TOOL`), and `execute_tool` dispatcher
- `support_agent/help_center.py` — RAG: `load_chunks` (one chunk per `## ` section), `GeminiEmbedder` (one `batchEmbedContents` POST with `httpx2`), `build_index` (sqlite-vec `vec0` table plus `index_info` with the model), `HelpCenter.search`, `open_help_center` (None when there is no index)
- `support_agent/build_index.py` — CLI that builds `data/help_center.db`
- `support_agent/eval_retrieval.py` — retrieval evals: `load_questions`, `score_question`, `summarize`, `run_variant`, `LocalEmbedder` (sentence-transformers, imported only with `--local-model`)
- `evals/retrieval_questions.json` — labelled questions; `expected` lists every article that answers one, empty for no answer
- `requirements-eval.txt` — optional extras for the local-model comparison; never needed by the agent or a deploy
- `help_center/<es|ja|en>/<article>.md` — the help-center articles; the same file names in every language
- `support_agent/prompts.py` — `build_system_prompt(setting, identifiers, style)`: the store policies shared by every channel plus the three parts a channel supplies (store name: Kumo Market). `SYSTEM_PROMPT` is the text chat's prompt, `VOICE_SYSTEM_PROMPT` the voice call's
- `support_agent/channels.py` — `Channel` (name, system prompt, fallback message, optional per-language fallbacks), `TEXT_CHANNEL` and `VOICE_CHANNEL`
- `support_agent/config.py` — `Settings` from env (`ANTHROPIC_MODEL`, optional `ANTHROPIC_EFFORT`, `AGENT_MAX_ITERATIONS`) and `VoiceSettings` (`GROQ_API_KEY`, `STT_MODEL`, optional `TTS_VOICE_ES/JA/EN`)
- `support_agent/agent.py` — `SupportAgent.reply()`, the hand-written loop; returns `AgentReply` (text, stop_reason, iterations, latency_ms, model_calls, tool_calls, usage, error). `build_agent(conn, settings, channel)` creates the live one
- `support_agent/conversation_log.py` — `ConversationLog`: one JSON file per conversation (`record_turn`, `save(transcript)`); accepts free-form `metadata` and the `channel`; `record_turn(..., voice=...)` stores a spoken turn's data; `VOICE_STAGES` names the timed stages
- `support_agent/latency_report.py` — reads logs, `summarize` (count, average, worst per stage; per language; slowest turn) and the report CLI
- `support_agent/cli.py` + `__main__.py` — entry point and terminal chat, the interface of the text channel; `run_chat` takes injectable `read`/`write` so tests can script it. `--voice` hands over to `voice/chat.py`
- `support_agent/voice/` — the voice channel's interface (imported only with `--voice`):
  - `speech.py` — `SpeechToText` / `TextToSpeech` protocols, `Transcript`, `SpeechError`, `LANGUAGES`
  - `audio.py` — `Audio` (mono int16 + sample rate, `to_wav`, `from_encoded`), `Microphone` (stream kept open, `record_while(is_held)`), `Speaker`
  - `stt_groq.py` — `GroqSpeechToText`: one HTTP POST with `httpx2`, returns text and language
  - `elevenlabs.py` — `ElevenLabsTextToSpeech` (raw `pcm_24000`, one multilingual voice) and `ElevenLabsSpeechToText` (Scribe; confidence is the average word `logprob`, not the same scale as Whisper's)
  - `providers.py` — `build_speech_to_text`, `build_text_to_speech` (ElevenLabs is wrapped in a fallback to edge-tts) and `speech_metadata`, from `VoiceSettings`
  - `tts_edge.py` — `EdgeTextToSpeech`: one voice per language, MP3 decoded with `soundfile`
  - `keys.py` — `PushToTalkKey`: `wait()` -> TALK / NEW / QUIT, `is_held()`, `drain()`; Windows only
  - `pipeline.py` — `VoiceConversation`: `listen(audio)` -> `Heard`, `ask_to_repeat(heard)`, `answer(heard)` -> `Answer`. All the logic of a spoken turn, with no key, microphone or speaker
  - `chat.py` — `run_voice_chat` (every part injectable) and `start_voice_chat` (wires the real ones): only the key, microphone, speaker and printing
  - `scenarios.py` — spoken version of the scenarios: `spoken_lines`, `make_audio`, `audio_problems`, `check_voice`, `run_voice_scenario`
- `support_agent/run_voice_scenarios.py` — CLI that runs the spoken scenarios and prints results plus latency
- `scenarios/audio/` — one MP3 per customer line plus `manifest.json` (the text each file was made from); committed, about 1 MB
- `scenarios/scenarios.json` — the ten scripted conversations and their expectations
- `support_agent/scenarios.py` — loading/validating scenarios, `check_expectations`, `run_scenario` (fresh in-memory seeded store per scenario)
- `support_agent/run_scenarios.py` — runner CLI: prints each conversation, writes `logs/scenarios/<run id>/` with `summary.json`
- `tests/` — unit tests; `tests/fakes.py` has the scripted `FakeClient` and response builders
- `data/` — SQLite database (generated, git-ignored)
- `logs/` — conversation logs (generated, git-ignored)

## Conventions

- Tools take the SQLite connection as first argument and return a dict: `{"ok": True, ...}` or `{"ok": False, "error_code", "message"}`. Error codes are stable identifiers the evals will rely on; do not rename them casually. The exception is `search_help_center`, which takes the `HelpCenter` instead (`execute_tool(..., help_center)`); its errors are `invalid_input` and `search_unavailable`, and its result has `query`, `embedding_model` and `results` (`article`, `language`, `title`, `section`, `text`, `score`).
- Help-center articles are the source of truth for general store questions, so they must agree with the policies in `prompts.py` (for example, no refund arrival times). A query must be embedded with the same model as the index: `HelpCenter` refuses an index built with another `EMBEDDING_MODEL`.
- Date-dependent tools accept a keyword-only `now` so tests never depend on the real clock. The agent's tool calls never pass `now`, so a test that seeds the store with a fixed `today` and lets the agent call a date-dependent tool must also freeze `support_agent.tools._utc_now` with `monkeypatch` (as `test_each_scenario_starts_from_a_fresh_store` does). Otherwise the test breaks weeks later, when the real date leaves the refund window.
- Tool unit tests use the small hand-written store in `tests/conftest.py`, not the seed data.
- Tests never call the real API: they script a `FakeClient` (`tests/fakes.py`). For a live check without typing, pipe lines into the chat: `printf '%s\n' "message" "/exit" | python -m support_agent`.
- The conversation history is append-only and model turns are stored unchanged (`response.content`, thinking blocks included). Do not edit or strip earlier turns.
- A test fails if any file in `support_agent/` contains a model name; the model only comes from `.env`.
- `SupportAgent.reply()` does not raise on API failures: it returns `stop_reason="api_error"` with `reply.error` set, so the turn is still logged.
- The log format is a contract for the evals: bump `SCHEMA_VERSION` in `conversation_log.py` when a field is renamed or removed. Adding fields is fine.
- On this project the API client must be created after `load_settings()` (which loads `.env`); see `build_agent`.
- Scenario checks stay deterministic and narrow (tool outcomes, forbidden strings). Judging language, tone or accuracy belongs to the future eval system, not to `check_expectations`.
- Scenarios depend on the anchor orders ORD-1001..ORD-1008 in `seed.py`; a test fails if a scenario mentions an order or email the seed does not have.
- The agent core is channel-independent. `SupportAgent.reply(text)` takes text and returns an `AgentReply`; it never reads input or produces output itself. Whatever depends on the channel goes in a `Channel` passed to both `SupportAgent` and `ConversationLog` (the same one to both), never in `agent.py`, `tools.py` or the shared policies of `prompts.py`. A new channel is a new `Channel` plus an interface that calls `reply()`.
- Voice code never decides what to answer: it only turns sound into the text passed to `reply()` and the reply back into sound. `agent.reply(text, language=...)` takes the language only to choose the fallback message; it is not sent to the model.
- Providers are chosen with `STT_PROVIDER` (`groq` | `elevenlabs`) and `TTS_PROVIDER` (`edge` | `elevenlabs`); their settings are only required for the chosen one. `FallbackTextToSpeech` in `speech.py` speaks with the backup when the primary raises, and each turn logs `voice.tts_provider`. Each provider class has a `name`.
- Speech providers sit behind the `SpeechToText` / `TextToSpeech` protocols and raise `SpeechError`; the voice loop catches it and keeps the chat alive. Unit tests use fakes (`tests/test_voice_chat.py`) and never touch the microphone, the speaker or the network.
- The speech-to-text model name comes from `STT_MODEL` in `.env`, like the Claude model.
- Every turn in a log has a `voice` key: `null` for a typed turn, and for a spoken one `language`, `detected_language`, `recording_seconds`, `speech_seconds` and `timings_ms` with `stt`, `llm`, `tts`, `total`. `llm` is the agent's own `latency_ms`. `total` runs from the end of the recording (0.2 s after the key is released) until the reply audio is ready to play, so it is slightly more than the three stages added up. `tts` and `total` are `null` when text-to-speech failed. These names are part of the log contract.
- `VoiceConversation.answer` saves the turn as soon as the agent answers and again once text-to-speech is timed: it mutates the `voice` dict it passed to `record_turn`. Keep the first save, it is what survives an interruption.
- A recording reaches the agent only if `listen` accepts it. Rejections, in order: `silence` (`Audio.loudness` under the silence level; checked first and without calling speech-to-text, because Whisper answers silence with a confident "Thank you."), `no_words`, `low_confidence` (`avg_logprob` under -1.0), `unsupported_language`, `stt_error`. A rejection is answered with the fixed `REPEAT_MESSAGES`, costs no model call, does not enter the agent's history and is logged as an `unheard_audio` entry in the log's top-level `events` list. Groq always reports `no_speech_prob` 0, so it is not used.
- Clips under 3 s are transcribed with the conversation's language as a hint (a Spanish "Sí." came back as an English "C." without it); longer clips are auto-detected so the customer can switch language. A wrong hint on a long clip produces garbage, so do not extend the hint to every clip.
- `scenarios.json` has an optional `voice_confirm_after` per scenario: the turns after which the spoken customer says "yes, that's right". Editing a scenario's turns requires `--make-audio`; a test fails while the manifest and the scenarios disagree.
- `ConversationLog.save` retries `os.replace` on `PermissionError`: on Windows the antivirus briefly locks a file that was just written.
- `tts_edge.py` calls `truststore.inject_into_ssl()` before importing `edge_tts`: the owner's antivirus re-signs HTTPS and edge-tts would fail certificate checks otherwise. Do not remove it or disable verification. `Communicate.stream_sync()` hung on that error, so the async API is used with a time limit.
- The voice prompt (`VOICE_*` in `prompts.py`) is new and may be tuned, but tell the owner what changed and why. It was adjusted in phase 8 (number words in the language being spoken, tracking numbers offered instead of recited) and in phase 10 (confirm order number, email and address before any tool; handing over to a human never waits for a confirmation, added after `ja_upset_customer` stopped escalating).
- The text channel is the default everywhere and its system prompt must stay byte-identical unless the owner agrees to a change: logs identify the prompt by `system_prompt_sha256`. Logs also carry the channel name in `channel`.
- Do not tune the system prompt just to make a scenario pass without telling the owner; a failing scenario is information.
