# Changelog

## [Unreleased]

## [0.6.0] - 2026-12-14

### Changed

- Moves the `agent` feature to weirdnet-agent 0.6 (from 0.5), the weirdnet-agent release on weirdnet-net 0.9; code that also uses weirdnet-agent needs 0.6 as well.

## [0.5.7] - 2026-12-02

### Added

- Catalog entries `inkling-2-mini` (Inkling 2 Mini, ggml-org's IQ4_NL GGUF with its Q8_0 vision projector, Apache-2.0; the launch values of Caveling 2 Mini), and the vLLM chat checkpoints `qwen3-vl-8b` (Qwen3-VL 8B Instruct, four shards, Apache-2.0) and `qwen3.8-27b-nvfp4` (RadixArk's NVFP4 quantization of Qwen3.8 27B, three shards, Apache-2.0), with `hw` constants `INKLING_2_MINI`, `QWEN3_VL_8B` and `QWEN3_8_27B_NVFP4`. Sizes, SHA-256 and Hub commits are from the Hugging Face API.

### Changed

- `hw::plan` proposes GGUF chat models only; the vLLM chat checkpoints are listed by `hw::by_purpose`.

### Fixed

- The KV cache of `caveling-2-mini` is sized at eight full-context layer caches per token, not four: layers 11 and 17 sit in the looped core, which keeps a cache for each of its three passes. Its `footprint` grows by the difference.

## [0.5.6] - 2026-12-02

### Added

- Catalog entries `caveling-2-mini` (Caveling 2 Mini, the Q4_K_M GGUF with its Q8_0 vision projector, Apache-2.0), and the speech-to-text checkpoints `qwen3-asr-1.7b` (two shards, Apache-2.0), `whisper-large-v3-turbo` (MIT) and `cohere-transcribe-03-2026` (gated, Apache-2.0), with `hw` constants `CAVELING_2_MINI`, `QWEN3_ASR_1_7B`, `WHISPER_LARGE_V3_TURBO` and `COHERE_TRANSCRIBE_03_2026`.
- `CatalogEntry::files` (every weights file with its own size and SHA-256), `is_sharded` and `weights_bytes`: a sharded checkpoint lists its shards, an entry with one file just `spec`.
- `CatalogEntry::engine_args` (extra engine arguments: `--trust-remote-code` for Cohere Transcribe, `-fa on --jinja` for Caveling 2 Mini), `launch_context`, `launch_gpu_layers`, `revision` (the Hub commit the hashes were read at) and `gated`; `hw::gated`.
- `NVFP4` as a quantization name in `hf::quant_of`.

### Changed

- `download` refuses a file of a gated catalog entry, before any request, when the store has no Hugging Face token.
- `hw::transcriber` picks among the GGUF entries only (llama.cpp runs them); the vLLM checkpoints are listed by `hw::by_purpose`.
- `CatalogEntry::footprint` counts every shard.

### Fixed

- `hf::parse_files` (and so `Hub::models` and `repo_files`) leaves out `dspark-` draft models and `imatrix` files, which a repo's smallest-file pick chose over the model.

## [0.5.5] - 2026-11-27

### Added

- Text to speech: `Purpose::Speak` (the `speak` role); catalog entries `qwen3-tts-0.6b-customvoice`, `qwen3-tts-0.6b-base`, `qwen3-tts-1.7b-customvoice`, `qwen3-tts-1.7b-voicedesign` (Qwen repos for vLLM-Omni), `qwen3-tts-1.7b-base`, `kokoro-82m`, `voxcpm2` and `fish-audio-drama-3` (ggml-org GGUFs with pinned projectors), with `hw` constants; `hw::speaker`; `CatalogEntry::speaks`, `speech`, `license`, `restricted` and `is_gguf`.
- `speech`: `SpeechProfile`, `AudioFormat` and `CloneMode` (the wire form of `weirdnet_agent::speech`, with `From` both ways under `agent`), `SpeechProfile::or`, `from_gguf` for hand-placed GGUF speech models, `restricting_license` and `FISH_AUDIO_COMMUNITY`.
- Restricted licenses: `hw::restricted_license`, `Consent::accepting_license` and `accepts_license`; `download` refuses Fish Audio Drama 3's files without the license accepted.
- `LimitsRecord::speech` and `with_speech`, filled by `limits::measure` for speech models.
- `gguf`: `GgufHeader::languages` and `license`; `ProjectorInfo::speech`, `speech_projector`, `default_voice`, `voices` (read from a speech projector's tensor table), `speech_type` and `reads_audio`.
- `ModelLimits::video_frames_per_minute`, `with_video_frames_per_minute` and `video_frame_rate`.

### Changed

- With `agent`, `ModelLimits::to_media` and `from_media` carry the video fields (`video_max_seconds`, `video_max_bytes`, `video_frames_per_minute`).
- The `agent` feature needs `weirdnet-agent` 0.5.11.

## [0.5.4] - 2026-11-26

### Added

- `Purpose::Transcribe`, the `transcribe` role, with `Purpose::as_str`, `parse` and `Display`.
- A speech-to-text catalog entry, Voxtral Mini 3B (`hw::VOXTRAL_MINI_3B`), with its pinned projector (`CatalogEntry::projector`); `hw::transcriber`, `hw::by_purpose` and `CatalogEntry::transcribes`.
- `limits`: `ModelLimits` (context in use, images, audio, video and request limits; absent when unknown), `from_projector`, `measure` and `LimitsRecord`, with `agent`-feature conversions to and from `weirdnet_agent::MediaLimits`.
- `ModelStore::record_limits`, `limits`, `clear_limits` and `limits_path`; `StoredModel::limits`.
- `gguf::ProjectorInfo` on `GgufHeader::projector`: what a projector's header says it takes.
- `LlamaEngine::limits`: the context the engine runs with.

### Changed

- `CatalogEntry::footprint` counts an entry's projector.
- The `agent` feature needs `weirdnet-agent` 0.5.7.

## [0.5.3] - 2026-11-24

### Added

- `artifact`: `inspect` reads and hashes local model files (GGUF models, split models, LoRA adapters and projectors; safetensors and MLX model directories; PEFT adapters) and refuses pickles, code and symlinks; `Artifact`, `ArtifactKind`, `ArtifactFormat`, `ArtifactFile`, `revision`, `read_safetensors`, `early_header`, `inspect_staged`.
- `Provenance` (`provenance.json`, `weirdnet-provenance/1`) with base, dataset, trainer and app fields.
- `ModelStore::import` (and `import_replacing`, `import_with`, `import_files`): verified, atomic placement with provenance, including `safetensors/<id>/`, `mlx/<id>/` and `projectors/<id>/` layouts; `dir_models`, `projectors`, `remove_projector`, `free_bytes`, `disk_space`, `bytes_by_origin`.
- `StoredModel::provenance` and `layout`, `StoredAdapter::provenance`; `GgufKind::Projector`.

### Changed

- `gguf::read_header` reports projector GGUFs as `GgufKind::Projector` instead of a model.
- An adapter's size leaves `provenance.json` out, as it does `adapter.json`.

## [0.5.2] - 2026-11-22

### Added

- LoRA adapters: `gguf::read_header` (`GgufHeader`, `GgufKind`) reads adapter GGUFs too; `Hub::adapters` (`RepoAdapter`, `AdapterFormat`) finds GGUF LoRA and PEFT adapters in a repo; `Hub::gguf_header`; `download_adapter` with `Consent::given_adapter`; `ModelStore::adapters`, `remove_adapter` and `adapter_dir` (`StoredAdapter`).
- `Search::with_adapters` and `SearchHit::adapter`; `hf::adapter_hint`.

### Changed

- Adapters are no longer models: `Hub::models` (and so fits), `ModelStore::list` and Hub searches leave them out.

## [0.5.1] - 2026-11-21

### Added

- `hf::Hub`: Hub search (`Search`, `SearchHit`), a repo's models with split GGUFs grouped (`RepoModel`, `group_files`, `quant_of`), and `gguf_info` to read a file's header through a `Range` request.
- `HfToken`: a Hugging Face token read on the downloading node (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, token files); `ModelStore::from_env` sends it to the public Hub only, `ModelStore::with_token` sets one for any Hub.
- `gguf::read_info`: the header fields that size the KV cache.
- `fit`: the largest file whose weights and KV cache fit a `Budget` (`choose`, `rank`, `FitOptions`).
- `download_parts`: split models, all parts under one consent.
- `ModelStore::list` and `ModelStore::remove_local`: models on disk, split parts grouped.

### Fixed

- `download` creates the file's own directory, so files in repo subdirectories download, and refuses file names that leave the store.

## [0.5.0] - 2026-11-20

### Changed

- Breaking: the `agent` feature needs `weirdnet-agent` 0.5. `LocalModel` reads text parts and refuses messages with images or audio (`ModelError::Unavailable`).

## [0.4.3] - 2026-11-20

### Changed

- Metadata and docs scrub; no API changes.

## [0.4.2] - 2026-11-19

### Changed

- The `agent` feature depends on `weirdnet-agent` `"0.4"` (any 0.4.x, 0.4.1 and later included) instead of exactly `=0.4.0`, so agent patch releases no longer need a weirdnet-model release.

## [0.4.1] - 2026-11-19

### Fixed

- `hw::plan()`: the note when no catalog chat model fits no longer names an application command (`ymirctl`); it says to add a smaller GGUF model.

## [0.4.0] - 2026-11-19

### Added

- `hw` module (from Ymir's `ymir-hw`): `detect()` finds NVIDIA (`nvidia-smi`), AMD (sysfs) and Apple silicon GPUs, CPU threads and system memory (Linux, Android, macOS, BSD, Windows); `budget()` gives the memory models may use; `catalog()`/`find()` list tiered chat and embedding models with footprints; `plan()` picks a main model, a stand-in and an embedding model that fit.

### Changed

- **Breaking for `agent` users:** the `agent` feature now depends on `weirdnet-agent` `=0.4.0` (was `=0.3.0`). `ModelBackend` is unchanged; roles added later to the now non-exhaustive `Role` are not sent to the model.

## [0.3.0] - 2026-11-19

### Changed

- **Breaking for `agent` users:** the `agent` feature now depends on `weirdnet-agent` `=0.3.0` (was `=0.2.0`), so `LocalModel` implements the 0.3.0 `ModelBackend`. `ModelBackend` itself is unchanged and no source changes were needed.

## [0.2.1] - 2026-11-19

### Changed

- The `agent` feature now depends on `weirdnet-agent` `=0.2.0` (was `^0.1`). `ModelBackend` is unchanged, so apps on agent 0.2 can use `LocalModel`.

## [0.2.0] - 2026-11-18

### Added

- `examples/model.rs`: `fetch`, `chat` (with timings) and `cpu` commands.
- `cpu` module: `cpu::check()`, `cpu::required()` and `cpu::missing()` say whether this CPU can run
  the compiled-in llama.cpp. `build.rs` works out which x86 instructions the build contains.
- `cpu-dispatch` feature: llama.cpp built for every CPU level (`GGML_BACKEND_DL` and
  `GGML_CPU_ALL_VARIANTS` through llama-cpp-2's `dynamic-backends`) and chosen at run time, with
  `llama::backends_dir()` and `llama::set_backends_dir()`. Apps ship the llama.cpp shared libraries;
  the README lists them.
- `Error::UnsupportedCpu` and `Error::NoCpuBackend`. Adding variants to `Error` is a breaking
  change.

### Changed

- `LlamaEngine::load` checks the CPU before any llama.cpp code runs. On a CPU without the
  instructions the build uses (AVX, AVX2, BMI2, FMA and F16C by default, so most x86 CPUs from
  before 2013) it returns `Error::UnsupportedCpu` instead of crashing with an illegal instruction.
  `llama::describe()` says `llama.cpp (unsupported CPU)` there.

### Fixed

- README named the cache override `WEIRDNET_MODEL_DIR`; the variable is `WEIRDNET_MODELS_DIR`.

## [0.1.0] - 2026-11-18

### Added

- Model catalog with Gemma 4 E2B and E4B GGUF defaults, a model store, and consent-gated Hugging Face downloads with resume, progress and SHA-256 verification.
- Hugging Face repo listing for GGUF files.
- Chat prompt rendering through the model's chat template, and a streaming tool-call parser.
- Worker thread with streaming generation and cancel, and an `Engine` trait with a mock for tests.
- `llama` feature (llama.cpp), `vulkan` and `metal` GPU features, and `agent` feature implementing `weirdnet_agent::ModelBackend`.
