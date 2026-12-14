# Handoff

Running log for [weirdnet-model](https://github.com/WeirdBrains/weirdnet-model), newest first. Shared rules: the collective `AGENTS.md` and this repo's [AGENTS.md](AGENTS.md).

## 2026-12-14: v0.6.0 released

- What changed: released v0.6.0 with the release tool from [f6c021e](https://github.com/WeirdBrains/weirdnet-model/commit/f6c021e439ae39efa5127aaab60cfd1b7743db7b): release commit [fe5c591](https://github.com/WeirdBrains/weirdnet-model/commit/fe5c591ff11d7e7ca6508b5db1002038855d1cd5), tag [v0.6.0](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.6.0), on [crates.io](https://crates.io/crates/weirdnet-model/0.6.0) and [docs.rs](https://docs.rs/weirdnet-model/0.6.0).
- Checks run: the release tool checks before the commit; CI on the release commit passed (CI run 49372172820).
- Not tested: live networks and devices.
- What's left and next: nothing for this release; the Weirdnet site lists v0.6.0.

## 2026-12-14: weirdnet-net 0.9 (release 0.6.0)

- What changed: weirdnet-agent 0.5.11 → 0.6.0 (feature `agent`); no code changes were needed. Commit: the one that adds this entry.
- Checks run: `cargo fmt --check`, `cargo clippy --locked --all-targets` (default and `--features llama,agent`) with `-D warnings`, `cargo test --locked --no-default-features --features agent`, `cargo test --locked --features llama,agent`, `cargo doc --no-deps --features llama,agent` with `-D warnings`.
- Not tested: live networks and devices.
- What's left and next: release v0.6.0 with the release tool from this commit once CI is green, then update the version on the Weirdnet site.

## 2026-12-02: release 0.5.7

What changed: release `v0.5.7` (tag [v0.5.7](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.7), the `release: v0.5.7` commit right after this entry). It ships the catalog work below (`59fd260`) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.7); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.7).

Release approval: m3talsmith approved patch releases without asking ("Don't ask about publishing").

Checks run: CI green on `814846f` (Linux check and cpu-dispatch, macOS, Windows); `cargo semver-checks` against 0.5.6 with `agent` and with `llama,agent` (no semver update required); the release script's checks from [release.toml](release.toml), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: as in the entry below.

## 2026-12-02: catalog: Inkling 2 Mini, Qwen3-VL 8B, Qwen3.8 27B NVFP4

What changed (`59fd260` on main, for release 0.5.7; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), requested for Michael by llm fu ("add inkling 2 mini as well and check for other models that we've been picking with our agents"):

- `inkling-2-mini` (chat; [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), the IQ4_NL file with the pinned Q8_0 vision projector, Apache-2.0). It has the launch values of `caveling-2-mini` (context 346112, 99 GPU layers, `-fa on --jinja`). Its file and projector hashes are the ones the Hub lists and the ones of the files the Ymir nodes run (checked by hashing the installed files).
- `qwen3-vl-8b` ([Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), four shards, Apache-2.0) and `qwen3.8-27b-nvfp4` ([RadixArk/Qwen3.8-27B-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4), three shards, Apache-2.0): vLLM checkpoints that agents run on the Ymir nodes. Sizes, SHA-256 and the Hub commits come from the Hugging Face API on 2026-12-02, and the commits are the snapshots the nodes hold. They are chat entries with `is_gguf()` false, so `hw::plan` now filters to GGUF chat models (no change for the existing entries) and an app that runs vLLM picks one through `hw::by_purpose`.
- Fix: the KV cache of `caveling-2-mini` (and so of Inkling 2 Mini, which has the same shape) is eight full-context layer caches per token, not four. The 0.5.6 figure counted layers 5, 11, 17 and 23 once; layers 11 and 17 are in the looped core, which keeps a cache for each of its three passes (the card says so, and the Ymir KV planner counts each pass). `footprint` for Caveling grows by about 6 GiB at 346112 tokens.

Survey of what the agents run against the catalog (the Ymir nodes' configs and model stores, the benchmark and live-test notes, the Ymir docs):

- In the catalog already: `caveling-2-mini`, `qwen3-asr-1.7b`, `voxcpm2`, `kokoro-82m`, `qwen3-embedding-0.6b`, `qwen3-14b`, `gemma-4-e2b`, `gemma-4-e4b`.
- Added here: `inkling-2-mini`, `qwen3-vl-8b`, `qwen3.8-27b-nvfp4`.
- Not added: `qwen3.6-35b-a3b` (the nodes run a Q4_K_M GGUF of 20,542,732,576 bytes with a Q8_0 projector that matches no file in unsloth's, bartowski's or any other Hub repo's listing, so its size, hash and revision cannot be verified from the Hub); `minimax-m2.5` (NVIDIA NVFP4, about 200 GiB pooled over two nodes with Ray, under the NVIDIA Open Model License; one catalog entry sizes one node); the gemma 4 E4B Q4_K_M file the nodes run as the stand-in (the catalog's Gemma 4 E4B is the Q4_0 file it pins itself); `qwen2.5-0.5b` (a fine-tuning test model); the NVFP4 checkpoints in the Hub cache that no node config uses, and a Qwen3.5 9B DeepSeek-V4-Pro distill GGUF that sits in a model directory with no config entry.
- `inkling-2-mini-training` is not touched.

Checks run: fmt; clippy `-D warnings` default, `--no-default-features` and `llama,agent`; tests default (132), `--no-default-features` (123), `agent` and `llama,agent` (131); `cargo doc -D warnings` with `llama,agent`; `cargo semver-checks` against 0.5.6 with `agent` and with `llama,agent`.

Not tested: `--all-features` (the `metal` and `vulkan` features need platform SDKs this Linux box lacks; CI covers `cpu-dispatch`); any real download or load of the new entries (the mock hub covers downloads); the KV figures of the two vLLM entries (computed from each model's `config.json`; Qwen3.8 27B's linear-attention layers keep a fixed state per request that the figure leaves out); that vLLM serves `qwen3.8-27b-nvfp4` on any GPU other than the Blackwell parts its card names.

What's left and next: the Ymir release that reads these entries; the site's model page for the new version.

## 2026-12-02: release 0.5.6

What changed: release `v0.5.6` (tag [v0.5.6](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.6), the `release: v0.5.6` commit right after this entry). It ships the catalog work below (`75b494b`) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.6); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.6).

Release approval: m3talsmith approved patch releases without asking ("Don't ask about publishing").

Checks run: CI green on `c86e521` (Linux check and cpu-dispatch, macOS, Windows); `cargo semver-checks` against 0.5.5 with `agent` and with `llama,agent` (no semver update required); the release script's checks from [release.toml](release.toml), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: as in the entry below.

## 2026-12-02: catalog: Caveling 2 Mini, vLLM speech-to-text, sharded entries, engine arguments

What changed (`75b494b` on main, for release 0.5.6; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), requested for Michael by llm fu (Caveling 2 Mini) and llm dev (speech-to-text):

- Catalog entries: `caveling-2-mini` (chat; [caveman-so/caveling-2-mini-GGUF](https://huggingface.co/caveman-so/caveling-2-mini-GGUF), the Q4_K_M file with the pinned Q8_0 vision projector, Apache-2.0), `qwen3-asr-1.7b` ([Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), two shards, Apache-2.0), `whisper-large-v3-turbo` ([openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), MIT) and `cohere-transcribe-03-2026` ([CohereLabs/cohere-transcribe-03-2026](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026), gated, Apache-2.0). Sizes, SHA-256 and the Hub commits from the Hugging Face API on 2026-12-02; they match llm dev's note.
- Sharded entries: `CatalogEntry::files()` lists every weights file as a `ModelSpec` with its own size and SHA-256 (the first is `spec`; all share the entry's id so one `Consent` covers `download_parts`); `is_sharded`, `weights_bytes`; `footprint` counts every shard. Existing entries are one file and unchanged.
- Engine arguments: `CatalogEntry::engine_args()` (`--trust-remote-code` for Cohere Transcribe, `-fa on --jinja` for Caveling 2 Mini), `launch_context()` (346112) and `launch_gpu_layers()` (99) for Caveling, `revision()` (the Hub commit, for vLLM's `--revision`), `gated()` and `hw::gated`; `download` refuses a gated entry's files without a token before any request. All are methods keyed by id, so `CatalogEntry` and `Purpose` did not change shape.
- `hf::parse_files` leaves out `dspark-` drafters and `imatrix` files (the smallest GGUF in the Caveling repo is the 386 MiB drafter, which a pull chose over the model); `quant_of` knows `NVFP4`.
- `hw::transcriber` picks among the GGUF entries only, so llama.cpp callers never get a vLLM checkpoint.

Checks run: fmt; clippy `-D warnings` default, `--no-default-features` and `llama,agent`; tests default, `--no-default-features`, `agent` and `llama,agent` (130 pass); `cargo doc -D warnings` with `llama,agent`; `cargo semver-checks` against 0.5.5 with `agent` and with `llama,agent` (no semver update required); weirdnet-backends 0.4.14 builds and its tests pass against this change (a scratch-only path patch, not committed).

Not tested: `--all-features` (the `metal` and `vulkan` features need platform SDKs this Linux box lacks; CI covers `cpu-dispatch`); any real download or load of the new models (the mock hub covers downloads); the Caveling KV figure (computed from the model's `config.json`: 4 full-attention layers, not measured), and Cohere Transcribe's (its `config.json` is gated, so it is sized like Qwen3-ASR's decoder, an upper bound).

Left out: `fishaudio/s2-pro`. Its card says SGLang serves it and its license is the [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md) (research and non-commercial; commercial use needs a separate license), a different license from Drama 3's, and no engine here serves it, so a speech profile would be a guess. A Qwen3-TTS Base entry already exists twice (`qwen3-tts-0.6b-base` for vLLM-Omni, `qwen3-tts-1.7b-base` as a GGUF).

What's left and next: the Ymir release that reads `files()`, `engine_args()` and `launch_context()` from the catalog; the site's model page for the new version.

## 2026-11-27: release 0.5.5

What changed: release `v0.5.5` (tag [v0.5.5](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.5), the `release: v0.5.5` commit right after this entry). It ships text to speech (`e0dbe7e`, entry below: `Purpose::Speak`, eight speech catalog entries with cited speech profiles, restricted-license downloads, speech detection from GGUF headers, video limits to the agent) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.5); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.5). The `agent` feature now needs [weirdnet-agent](https://crates.io/crates/weirdnet-agent) 0.5.11.

Release approval: m3talsmith approved patch releases without asking ("Don't ask about publishing").

Checks run: CI green on `e0dbe7e` (Linux check and cpu-dispatch, macOS, Windows); `cargo semver-checks` against 0.5.4 with `agent` and with `llama,agent` (no semver update required); the release script's checks from [release.toml](release.toml) (fmt, clippy `-D warnings` and tests with `llama,agent`, `cargo doc -D warnings`), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: as in the entry below (weirdnet-backends 0.4.10 serving speech and publishing `LimitsRecord::speech`; the site's model page for 0.5.5).

## 2026-11-27: text to speech: Purpose::Speak, speech catalog and profiles

What changed (on main, for release 0.5.5; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), the `weirdnet-model` part of Ymir's audio design (`docs/design/audio.md`, "Weirdnet crate spec", on Ymir's `audio-tts-design` branch), requested for Michael:

- `hw::Purpose::Speak` (`speak` on the wire, `Purpose::ALL`). Eight catalog entries with memory footprints: `qwen3-tts-0.6b-customvoice`, `qwen3-tts-0.6b-base`, `qwen3-tts-1.7b-customvoice` and `qwen3-tts-1.7b-voicedesign` (the Qwen repos vLLM-Omni serves; the shared speech tokenizer counts in `footprint`), and `qwen3-tts-1.7b-base`, `kokoro-82m`, `voxcpm2` and `fish-audio-drama-3` (ggml-org GGUFs with their pinned projectors). Sizes and SHA-256 from the Hugging Face API (2026-11-27). `hw::speaker` (largest unrestricted GGUF speaker that fits; `hw::plan` never proposes one), `CatalogEntry::speaks`, `speech`, `license`, `restricted`, `is_gguf`.
- `speech`: `SpeechProfile`, `AudioFormat`, `CloneMode` with the same fields and wire form as `weirdnet_agent::speech` (0.5.11), `From` both ways under `agent`, `SpeechProfile::or` (engine report over the catalog). Each catalog profile is cited to the model card and to llama.cpp's `docs/multimodal/tts.md` and llama-server README (GGUF) or vLLM-Omni's speech API (Qwen repos). Notable: ggml-org's Drama 3 projector has no codec encoder, so that entry does not clone ("Voice cloning is not supported yet", its card); ggml-org's Qwen3-TTS 1.7B Base projector has the speaker encoder only, so llama.cpp clones from the clip alone (`CloneMode::Audio`).
- Drama 3 is under the Fish Audio Community License (`speech::FISH_AUDIO_COMMUNITY`): `restricted`, never picked by `speaker`, and `download` refuses its files (by id, or from `ggml-org/drama-3-GGUF` or `fishaudio/drama-3` under any id) unless the consent carries `Consent::accepting_license("fish-audio-community")`; `hw::restricted_license`.
- Hand-placed GGUF speech models: `speech::from_gguf(model, projector)` from `clip.has_gen_audio_encoder`, `clip.gen.audio.projector_type` (`qwen3tts_gen`, `kokoro`, `voxcpm2_gen`, `drama3_gen`), the reference encoder, `general.languages`, the license and the projector's `voice.*` tensors. `limits::measure` fills the new `LimitsRecord::speech` so `weirdnet-backends` keeps it with `set_limits_store`. `gguf`: `GgufHeader::languages`, `license`; `ProjectorInfo::speech`, `speech_projector`, `default_voice`, `voices`, `speech_type`, `reads_audio`.
- `ModelLimits::video_frames_per_minute`; with `agent`, `to_media`/`from_media` now carry `video_max_seconds`, `video_max_bytes` and `video_frames_per_minute` (`weirdnet-agent` 0.5.10). The `agent` feature needs `weirdnet-agent` 0.5.11.

Checks run: `cargo fmt --check`; clippy `-D warnings` with default features, `agent` and `llama,agent`; tests with default features, `--no-default-features`, `agent` and `llama,agent`; `cargo doc -D warnings` with `llama,agent`; `cargo package --locked`; `cargo semver-checks` against 0.5.4 with `agent` and with `llama,agent` (no semver update required). `from_gguf` was run on the published headers of the four ggml-org speech GGUFs and their projectors and matches each catalog profile exactly.

Not tested: no speech model was downloaded or run; the profiles of the vLLM-Omni entries were not checked against a running vLLM-Omni; a Drama 3 projector with the codec encoder (its type name is assumed only through `clip.has_audio_encoder`).

What's left and next: release 0.5.5. Then `weirdnet-backends` 0.4.10 can merge `CatalogEntry::speech` and `LimitsRecord::speech` with what the engine reports at load (`SpeechProfile::or`, then `to_agent()`), and Ymir's download path passes `--accept-license` through `Consent::accepting_license`.

## 2026-11-26: release 0.5.4

What changed: release `v0.5.4` (tag [v0.5.4](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.4), the `release: v0.5.4` commit right after this entry). It ships speech to text and measured model limits (`86980ef`, entry below) and CI on macOS and Windows (`5a70d34`) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.4); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.4).

Release approval: m3talsmith approved patch releases without asking ("Don't ask about publishing").

Checks run: CI green on `86980ef` (Linux check and cpu-dispatch, macOS, Windows); `cargo semver-checks` against 0.5.3 with `agent` and with `llama,agent` (no semver update required); the release script's checks from [release.toml](release.toml) (fmt, clippy `-D warnings` and tests with `llama,agent`, `cargo doc -D warnings`), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: as in the entry below (weirdnet-agent `Transcribe` purpose and route; weirdnet-backends measuring limits at load and calling the transcriber).

## 2026-11-26: speech to text and measured model limits

What changed (on main, for release 0.5.4; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), the `weirdnet-model` part of the video design ([Ymir](https://github.com/WeirdBrains/ymir/blob/feature/video-upload/docs/design/video.md), [Bragi](https://github.com/WeirdBrains/bragi/blob/feature/video-upload/docs/design/video.md)):

- `hw::Purpose::Transcribe` (`transcribe` on the wire), with `Purpose::as_str`, `parse` and `Display`. The catalog gains Voxtral Mini 3B (`hw::VOXTRAL_MINI_3B`, `ggml-org/Voxtral-Mini-3B-2507-GGUF`, Q4_K_M) with its pinned audio projector (`CatalogEntry::projector`), which `footprint` now counts; `hw::transcriber`, `hw::by_purpose`, `CatalogEntry::transcribes`. `hw::plan` never picks it.
- `limits`: `ModelLimits` (context in use, images, audio per minute and per 30-second piece, video, request bytes; every field absent when unknown), `or`, `tightest`, `image_cost`, `audio_cost`; `from_projector` (Gemma 3, Qwen-VL, Voxtral, Ultravox and Qwen2 audio projectors, as llama.cpp's `mtmd` computes them); `measure` (model and projector headers at load, with the context the node runs at, never the trained one); `LimitsRecord` (`weirdnet-limits/1`, `LimitSource`, unknown fields kept). With `agent`: `to_media`, `from_media` and `From` both ways with `weirdnet_agent::MediaLimits` (the agent requirement is now 0.5.7).
- `ModelStore::record_limits`, `limits`, `clear_limits`, `limits_path`: the record sits next to a GGUF's first file (`<file>.limits.json`) or inside a directory model (`.limits.json`), is dropped when the model's size changes, and goes with `remove_local`. `StoredModel::limits` is filled by `list` and `dir_models`.
- `gguf::ProjectorInfo` on `GgufHeader::projector`; `LlamaEngine::limits`.

Checks run: `cargo fmt --check`; clippy `-D warnings` with default features, `agent`, `--no-default-features` and `llama,agent`; tests with default features and `--no-default-features` (99 passed), `agent` (106) and `llama,agent` (107 passed, 2 ignored); the 2 ignored real-model tests with a local Qwen2.5 0.5B GGUF; `cargo doc -D warnings` with `llama,agent`; `cargo semver-checks` against 0.5.3 with `agent` and with `llama,agent` (no semver update required). `from_projector` and `measure` were also run against the headers of the published Voxtral, Gemma 3, Gemma 4, Qwen2.5-VL, Qwen2.5-Omni and Ultravox projector files.

Not tested: transcribing real audio with Voxtral (no model was downloaded or run); token counts against a running llama-server; Gemma 4's projectors (`gemma4v`, `gemma4a`) and other projector types are left absent rather than computed.

What's left and next: release 0.5.4. Then [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends) can call `limits::measure` when it loads a model (with its `--ctx-size` per slot and any `--image-max-tokens`) and record it; [weirdnet-agent](https://github.com/WeirdBrains/weirdnet-agent)'s catalog `Purpose` needs a `transcribe` variant for the transcription route.

## 2026-11-26: CI on macOS and Windows

What changed: [CI](.github/workflows/ci.yml) gets a `platforms` job on `macos-latest` and `windows-latest`: clippy `-D warnings` and tests with default features, tests with `agent` only, and clippy and tests with `llama,agent` (llama.cpp built from source with the runner's compiler). Linux keeps the full `check` and `cpu-dispatch` jobs.

Checks run: none locally for this commit (workflow only); the first run on main is the check.

Not tested: `cpu-dispatch`, Vulkan and Metal on macOS and Windows.

What's left and next: the speech-to-text catalog entry and measured model limits for the [video design](https://github.com/WeirdBrains/ymir/blob/feature/video-upload/docs/design/video.md), then release 0.5.4.

## 2026-11-24: release 0.5.3

What changed: release `v0.5.3` (tag [v0.5.3](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.3), the `release: v0.5.3` commit right after this entry). It ships the model upload work below (`a3c3ad1`) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.3); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.3).

Release approval: m3talsmith approved publishing 0.5.3 to crates.io once main is green (2026-11-24, 9:21 PM ET).

Checks run: CI green on `a3c3ad1`; the release script's checks from [release.toml](release.toml) (fmt, clippy `-D warnings` and tests with `llama,agent`, `cargo doc -D warnings`), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends) 0.4.4 moves to `weirdnet-model = "0.5.3"` and adds uploads to `models/1`.

## 2026-11-24: model uploads (artifact inspection, import, provenance)

What changed (on main, for release 0.5.3; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), the model side of the [model upload plan](https://github.com/WeirdBrains/ymir/blob/feature/model-upload-plan/docs/design/model-upload.md), for uploads in [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends):

- `artifact`: `inspect` / `inspect_with` / `inspect_staged` read model files and folders made elsewhere into an `Artifact` (`ArtifactKind`: model, adapter, projector; `ArtifactFormat`: GGUF with its split parts, safetensors, MLX; `ArtifactFile` with SHA-256 hashed while streaming; a content `revision`). GGUF, PEFT (`adapter_config.json` + `adapter_model.safetensors`), Hugging Face safetensors (`config.json`, sharded with an index that must cover every shard) and MLX folders are accepted; pickles, `.py` files, symlinks, other extensions and paths that leave the folder are refused with `Error::Model`. `read_safetensors` and `early_header` check headers from the first bytes. There is no PEFT format variant: adapters reuse `hf::AdapterFormat`.
- `Provenance` (`provenance.json`, format `weirdnet-provenance/1`): origin, license, base, dataset, trainer, uploader and time, unknown fields kept. `StoredModel` and `StoredAdapter` carry it; `StoredModel::layout` (`ModelLayout`). An adapter's size leaves `provenance.json` out.
- `gguf`: `GgufKind::Projector` for vision projector files (`general.type` = `mmproj` or the `clip` architecture).
- `ModelStore`: `import`, `import_replacing`, `import_with` and `import_files` (inspects once) move staged files into place (GGUF models in `<id>/` under their own names, `adapters/`, `projectors/`, `safetensors/`, `mlx/`), write `provenance.json` (and `adapter.json` for adapters), roll back on failure and swap atomically on replace. `dir_models`, `model_dir`, `projectors`, `projector_dir`, `remove_projector`, `disk_space`, `free_bytes`, `bytes_by_origin`. Staging for partial uploads lives outside the store (the caller's choice).

Release approval: m3talsmith approved publishing 0.5.3 to crates.io once main is green (2026-11-24, 9:21 PM ET), together with weirdnet-backends 0.4.4.

Checks run: the `release.toml` checks (fmt; clippy `-D warnings` with `llama,agent`; tests with `llama,agent`, 91 passed, 2 ignored; `cargo doc -D warnings`); `cargo semver-checks` against 0.5.2 with `llama,agent` (no semver update required). Tests use temporary folders with generated GGUF, safetensors, PEFT and MLX files.

Not tested: real Hugging Face, MLX or PEFT checkpoints from training tools; very large files (multi-GB) and imports across filesystems (the copy fallback runs only when rename fails); Windows and macOS.

What's left and next: release 0.5.3, then weirdnet-backends 0.4.4 (upload, fetch and peer pull in `models/1`) moves to `weirdnet-model = "0.5.3"`. Device roles in weirdnet-sync grants are already free-form app strings, so no sync or agent change is needed; m3talsmith chose that any linked device may upload, so no any-of-roles helper was added to `RosterAuth`.

## 2026-11-22: LoRA adapters merged to main

What changed: fast-forwards main to [lora-adapters](https://github.com/WeirdBrains/weirdnet-model/tree/lora-adapters) (`78711f0`); main is ready for 0.5.2, not released. No code changes in the merge.

Checks run: the `release.toml` checks on this checkout after the fast-forward (fmt, clippy `-D warnings` with `llama,agent`, tests with `llama,agent` — 70 passed, 2 ignored; `cargo doc -D warnings`); `cargo semver-checks` against 0.5.1 earlier today (no semver update required beyond a patch).

Not tested: as in the entry below.

What's left and next: release 0.5.2 (approved), then weirdnet-backends 0.4.0 (its lora-adapters branch) moves to `weirdnet-model = "0.5.2"`.


## 2026-11-22: LoRA adapters (branch `lora-adapters`)

What changed (branch [lora-adapters](https://github.com/WeirdBrains/weirdnet-model/tree/lora-adapters), unreleased; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`), for LoRA serving in [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends):

- `gguf::read_header` with `GgufHeader` and `GgufKind`: reads adapter GGUFs (`general.type` = `adapter`, `adapter.type`, `adapter.lora.alpha`, base model from `general.base_model.0.repo_url`); `read_info` is unchanged.
- `hf`: `Hub::adapters` (`RepoAdapter`, `AdapterFormat`: GGUF LoRA and PEFT), `Hub::gguf_header`, `adapter_hint`, `Search::with_adapters` and `SearchHit::adapter`. `Hub::models` drops hinted files whose header says adapter.
- `download_adapter` with `Consent::given_adapter` into `adapters/<id>/` (same resume and SHA-256 checks, plus a path-free `adapter.json`); `ModelStore::adapters`, `remove_adapter`, `adapter_dir`; `list` skips adapters.

Checks run: `cargo fmt --check`; clippy `-D warnings` default, `agent` and `llama,agent`; tests with `llama,agent` (70 passed, MockHub with a LoRA GGUF header and PEFT layouts); `cargo doc -D warnings`.

Not tested: a real Hub adapter repo; `cargo semver-checks` against 0.5.1 had not finished at this push.

What's left and next: semver check; merge to main; proposed release 0.5.2 (additive) once m3talsmith approves, before weirdnet-backends 0.4.0.

## 2026-11-21: release 0.5.1

What changed: release `v0.5.1` (tag [v0.5.1](https://github.com/WeirdBrains/weirdnet-model/releases/tag/v0.5.1), the `release: v0.5.1` commit right after this entry), approved by m3talsmith. It ships the Hub search, fit chooser, token, split-download, list and remove work below (5b0c043) to [crates.io](https://crates.io/crates/weirdnet-model/0.5.1); docs at [docs.rs](https://docs.rs/weirdnet-model/0.5.1).

Checks run: the release script's checks from [release.toml](release.toml) (fmt, clippy `-D warnings` and tests with `llama,agent`, `cargo doc -D warnings`), then `cargo publish`.

Not tested: as in the entry below.

What's left and next: [weirdnet-backends](https://github.com/WeirdBrains/weirdnet-backends) 0.3.0 moves to `weirdnet-model = "0.5.1"`.

## 2026-11-21: Hub search, fit chooser, token, split downloads, list and remove

What changed (commit 5b0c043, on main, unreleased; see [CHANGELOG.md](CHANGELOG.md) `Unreleased`):

- `hf::Hub`: `search` (GGUF repos, most downloaded first), `models` (a repo's GGUFs with split files grouped into one `RepoModel`, quantization from the file name), `gguf_info` (the header through a `Range` request, for KV sizing). `check_file` keeps repo file names inside the store.
- `HfToken`: read on the downloading node from `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or the Hugging Face token files. `ModelStore::from_env` sends it to the public Hub only; `with_token` to any Hub. Redacted `Debug`, no serde, and redirects to other hosts drop it.
- `gguf::read_info`, `fit::{choose, rank, measure, FitOptions}`: the largest complete model whose weights plus KV cache (plus 10%) fit a `hw::Budget`.
- `download_parts` for split models under one consent; `download` creates subdirectories. `ModelStore::list` and `remove_local`.

Checks run: `cargo fmt --check`; clippy `-D warnings` default, `--features agent` and `--features llama,agent`; tests default, `--no-default-features --features agent` and `--features llama,agent` (62 passed); `cargo doc` with `-D warnings`; `cargo package`. All tests use a local mock Hub. `live_hub` (ignored) was run once against the real Hub: search, a repo's models, a Gemma 4 header and a fit all worked.

Not tested: a real gated repo with a token; a real split-model download (only the mock); Windows; the `cpu-dispatch` build.

What's left and next: a patch release (proposed 0.5.1, additive) once m3talsmith approves it; then `weirdnet-backends` moves its `models/1` branch onto it.
