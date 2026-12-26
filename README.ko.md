<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>Mac에 최적화된 LLM 추론 서버</b><br>Continuous Batching과 다단계 KV 캐시로 최적화된 추론 서버를, 메뉴바에서 편리하게</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#설치">설치</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#기능">기능</a> ·
  <a href="#모델">모델</a> ·
  <a href="#cli-설정">CLI 설정</a> ·
  <a href="https://omlx.ai/benchmarks">벤치마크</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh.md">中文</a> ·
  <b>한국어</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX 관리자 대시보드" width="800">
</p>

> *맥에서 LLM서버 많이 써보셨나요? 다들 많은 불편함을 겪으셨을 겁니다. 어떤 서버는 터미널에서 온갖 명령어를 입력해야 해서 불편하고, 어떤 서버는 GUI인데 이게 편리한가? 싶을만큼 너무 복잡하죠. 저는 그냥 자주 쓰는 모델을 고정 로딩하고, 무거운 모델은 필요할 때 자동으로 교체하고, 컨텍스트 제한을 설정하고, 모든 걸 그냥 쉽고 빠르게 사용하고 싶었습니다.*
>
> *oMLX는 Hot Cache-메모리와 Cold Cache-SSD의 두 계층에 걸쳐 KV캐시를 유지합니다. 대화 중간에 컨텍스트가 바뀌어도 모든 과거 컨텍스트가 캐시에 남습니다. Claude Code 같은 도구로 실제 코딩 작업을 해보셨나요? oMLX와 함께라면 가능합니다.*

## 설치

### macOS 앱

[Releases](https://github.com/jundot/omlx/releases)에서 `.dmg`를 다운로드하고, Applications에 드래그하면 끝입니다. 앱 내 자동 업데이트를 지원하므로 이후 업그레이드는 클릭 한 번이면 됩니다. macOS 앱은 `~/.omlx/bin/omlx` CLI shim도 설치하므로 터미널 명령이나 Apple Shortcuts에서 앱이 관리하는 서버를 제어할 수 있습니다.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # 네이티브 커스텀 커널 포함 (전체 Xcode 필요)
# 전체 Xcode가 없다면 brew install jundot/omlx/omlx 로 커널 없이 설치

# 최신 버전으로 업그레이드
brew update && brew upgrade omlx

# 백그라운드 서비스로 실행 (크래시 시 자동 재시작)
omlx start

# 선택사항: MCP (Model Context Protocol) 지원, 설치 후 재시작해야 적용
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### 소스에서 설치

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # 웹 UI와 네이티브 커스텀 커널까지 editable 설치
# 전체 Xcode가 없다면 make install-no-kernels 로 커널 없이 설치
make mcp                    # 선택: MCP 지원 추가, `omlx serve` 재시작 후 적용
```

macOS 15.0+ (Sequoia), Python 3.11–3.13, Apple Silicon (M1/M2/M3/M4/M5)이 필요합니다.

> **네이티브 커스텀 커널 관련 노트:** GLM-5.2, MiniMax M3, Qwen3.5에는 커널이
> 필요합니다. 커널이 없으면 해당 모델 계열은 아무런 경고 없이 훨씬 느린 일반 경로로
> 폴백합니다. GLM-5.2의 경우 fused DSA 프리필이 커널을 쓸 때 약 30배 빠르고(M3
> Ultra에서 845 vs ~29 tok/s 측정), 폴백 경로는 메모리도 더 씁니다(#2137).
> `make install` 은 커널을 빌드하고 모두 로드되는지 확인합니다. 여기에는 Metal
> 툴체인이 포함된 전체 Xcode가 필요합니다(`xcodebuild -downloadComponent
> MetalToolchain`). Command Line Tools만으로는 제공되지 않습니다(`xcrun: error:
> unable to find utility "metal"`). Xcode가 없다면 커널이 미리 컴파일되어 포함된
> 공식 DMG를 쓰거나 `make install-no-kernels` 를 사용하세요. 일반 `pip install -e .`
> 도 커널을 빌드하지 않습니다. `make kernels` 는 커널만 처음부터 다시 빌드합니다.
> Homebrew에서는 `--with-custom-kernel` 로 빌드하며, 이 빌드에도 전체 Xcode가
> 필요합니다. 어떤 설치든 확인하려면:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## 빠른 시작

### macOS 앱

Applications 폴더에서 oMLX를 실행하세요. 환영 화면에서 세 단계만 따라하면 됩니다 — 모델 디렉토리 설정, 서버 시작, 첫 모델 다운로드. 끝입니다. OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, DeepSeek Harness에 연결하려면 [통합](#통합)을 참조하세요.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX 환영 화면" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX 메뉴 바" width="240">
</p>

### CLI

```bash
# 관리형 백그라운드 서버 (macOS 앱 또는 Homebrew 설치)
omlx start
omlx stop
omlx restart

# 현재 터미널에 붙는 foreground 서버
omlx serve --model-dir ~/models
```

서버가 하위 디렉토리에서 LLM, VLM, 임베딩 모델, 리랭커를 자동으로 탐색합니다. OpenAI 호환 클라이언트에서 `http://localhost:8000/v1`로 연결할 수 있습니다. 내장 채팅 UI도 `http://localhost:8000/admin/chat`에서 사용 가능합니다.

### Homebrew 서비스

Homebrew로 설치한 경우 oMLX를 관리형 백그라운드 서비스로 실행할 수 있습니다:

```bash
omlx start                    # brew services를 통해 시작
omlx stop                     # 중지
omlx restart                  # 재시작

brew services start omlx    # 시작 (크래시 시 자동 재시작)
brew services stop omlx     # 중지
brew services restart omlx  # 재시작
brew services info omlx     # 상태 확인
```

서비스는 기본 설정으로 `omlx serve`를 실행합니다 (`~/.omlx/models`, 포트 8000). `omlx start`, `omlx stop`, `omlx restart`는 공통 lifecycle 명령이며, Homebrew 설치에서는 `brew services`로 위임됩니다. 커스터마이즈하려면 `omlx serve --model-dir /your/path`를 한 번 실행하여 `~/.omlx/settings.json`에 설정을 저장하세요.

로그는 두 곳에 기록됩니다:
- **서비스 로그**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **서버 로그**: `~/.omlx/logs/server.log` (구조화된 애플리케이션 로그)

## 기능

Apple Silicon에서 텍스트 LLM, 비전-언어 모델(VLM), OCR 모델, 임베딩 모델, 리랭커를 지원합니다.

### 관리자 대시보드

`/admin`에서 실시간 모니터링, 모델 관리, 채팅, 벤치마크, 모델별 설정을 위한 웹 UI를 제공합니다. 한국어, 영어, 일본어, 중국어, 프랑스어, 러시아어, 스페인어, 브라질 포르투갈어를 지원합니다. 모든 CDN 의존성이 번들되어 완전한 오프라인 운영이 가능합니다.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX 관리자 대시보드" width="720">
</p>

### 실험적 멀티 Mac 추론

소스 빌드에서는 다운로드한 하나의 언어 모델을 메모리 용량이 서로 다른 여러 Mac에
나누어, Ring 또는 Thunderbolt RDMA/JACCL 위에서 MLX 파이프라인 랭크로 실행할 수
있습니다. Cluster 대시보드가 읽기 전용 피어 탐색, 엄격한 SSH/런타임 검증, 바이트
단위의 불균등 샤드 계획, 실측 기반 연산/링크 재분배, 여유 메모리를 고려한 실행
튜닝, 활성화, 그리고 양쪽 Mac의 실시간 샤드/성능 맵을 담당합니다. Interactive,
balanced, throughput 프로파일에서 coalesced 배칭, 프롬프트 캐시 어피니티, 회전 KV
한도, Ring 연결 튜닝, 그리고 기능 게이트가 적용된 실험적 토큰 전용 출력 경로를
설정할 수 있습니다. 설정 방법, 보안 경계, 현재 제약, 실제 하드웨어 검증 체크리스트는
[Mac 간 분산 추론](docs/experimental/distributed-cluster.md)을 참조하세요.

### 비전-언어 모델

텍스트 LLM과 동일한 연속 배칭 및 계층형 KV 캐시 스택으로 VLM을 실행합니다. 멀티 이미지 채팅, base64/URL/파일 이미지 입력, 비전 컨텍스트를 활용한 Tool calling을 지원합니다. OCR 모델(DeepSeek-OCR, DOTS-OCR, GLM-OCR)은 자동 감지되며 최적화된 프롬프트가 적용됩니다.

### 계층형 KV 캐시 (Hot + Cold)

vLLM에서 영감을 받은 블록 기반 KV 캐시 관리로, 프리픽스 공유와 Copy-on-Write를 지원합니다. 캐시는 두 계층으로 나뉩니다:

- **Hot 캐시 (RAM)**: 자주 사용하는 블록을 메모리에 유지합니다.
- **Cold 캐시 (SSD)**: Hot 캐시가 가득 차면 블록이 safetensors 형식으로 SSD에 저장됩니다. 다음 요청에서 같은 프리픽스가 있으면 처음부터 다시 계산할 필요 없이 디스크에서 바로 복원됩니다 — 서버를 재시작해도 유지됩니다.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold 캐시" width="720">
</p>

### 연속 배칭

mlx-lm의 BatchGenerator를 통해 동시 요청을 처리합니다. 최대 동시 요청 수는 CLI 또는 관리자 패널에서 설정할 수 있습니다.

### Claude Code 최적화

Claude Code에서 작은 컨텍스트 모델을 실행할 수 있도록 토큰 수를 스케일링하는 대신 모델의 실제 컨텍스트 윈도우를 기준으로 자동 Compact를 트리거하고, 긴 프리필 동안 읽기 타임아웃을 방지하는 SSE keep-alive를 제공합니다.

### 멀티 모델 서빙

동일한 서버에서 LLM, VLM, 임베딩 모델, 리랭커를 로드합니다. 자동 및 수동 제어를 조합하여 모델을 관리합니다:

- **LRU 언로드**: 메모리가 부족하면 가장 오래 사용하지 않은 모델이 자동으로 언로드됩니다.
- **수동 로드/언로드**: 관리자 패널의 상태 표시를 클릭해서 모델을 바로 로드하거나 언로드할 수 있습니다.
- **모델 고정**: 자주 사용하는 모델을 고정하여 항상 로드된 상태를 유지합니다.
- **모델별 TTL**: 모델별 유휴 타임아웃을 설정하여 일정 시간 비활성 후 자동 언로드합니다.
- **프로세스 메모리 제한**: 전체 메모리 제한 (기본값: 시스템 RAM - 8GB)으로 시스템 OOM을 방지합니다.

### 모델별 설정

관리자 패널에서 샘플링 파라미터, 채팅 템플릿 파라미터, TTL, 모델 별칭, 모델 타입 오버라이드 등을 모델별로 설정합니다. 서버 재시작 없이 즉시 적용됩니다.

- **모델 별칭**: 커스텀 API 표시 이름을 설정합니다. `/v1/models`에서 별칭을 반환하며, 요청 시 별칭과 디렉토리 이름 모두 사용 가능합니다.
- **모델 타입 오버라이드**: 자동 감지와 관계없이 LLM 또는 VLM으로 수동 설정합니다.
- **프로파일**: 모델별 설정을 이름이 지정된 번들로 저장하고 관리자 패널에서 전환합니다. 프로파일은 선택적으로 자체 모델로 노출할 수 있습니다: 그러면 `/v1/models`에 `<모델>:<프로파일>`(예: `qwen3-8b:thinking`)도 표시되며, 베이스 모델과 동일한 엔진에서 프로파일 설정을 요청마다 덮어써 동작합니다 — 추가 메모리나 재로드가 없습니다. 베이스 모델에 별칭이 있으면 노출되는 ID는 `<별칭>:<프로파일>` 형식으로 표시되고, 디렉토리 이름 형식도 베이스 모델과 마찬가지로 계속 작동합니다.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX 채팅 템플릿 파라미터" width="480">
</p>

### 내장 채팅

관리자 패널에서 로드된 모델과 직접 채팅할 수 있습니다. 대화 기록, 모델 전환, 다크 모드, 추론 모델 출력, 그리고 VLM/OCR 모델용 이미지 업로드를 지원합니다.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX 채팅" width="720">
</p>


### 모델 다운로드

관리자 대시보드에서 HuggingFace 모델을 MLX, GGUF 또는 전체 형식으로 직접 검색하고 다운로드합니다. 모델 카드를 확인한 뒤 받을 파일을 고를 수 있으며, MLX 체크포인트는 필요한 파일을 항상 받고 GGUF는 vision projector를 함께 받습니다.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX 모델 다운로드" width="720">
</p>

### 통합

관리자 대시보드에서 OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Mistral Vibe, DeepSeek Harness를 한 번의 클릭으로 설정할 수 있습니다. 설정 파일을 수동으로 편집할 필요가 없습니다.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX 통합" width="720">
</p>

`omlx launch codex`와 `omlx launch codex_app`은 서버의 채팅 모델 목록을 Codex에 전달합니다. CLI에서 `/model` 명령을 쓰거나 앱의 모델 선택 메뉴에서 모델을 바꿀 수 있습니다. 시작 모델은 `--model`, 저장된 Codex 모델, 서버 기본 모델 순으로 선택됩니다. Codex 0.148 이상이 필요하며, 서버에 모델을 추가하거나 삭제한 뒤에는 Codex를 다시 실행하세요.

`omlx launch copilot`은 서버의 채팅 모델 목록을 Copilot CLI에 전달합니다. `/model`로 모델을 바꿀 수 있고, 시작 모델은 `--model`, 저장된 Copilot 모델, 서버 기본 모델 순으로 선택됩니다. 모델 목록은 Copilot의 `providers.json`에 저장됩니다. 서버 API 키가 들어가는 파일이므로 파일 권한은 `0600`으로 설정됩니다. Copilot CLI 1.0.83 이상이 필요하며, 서버에 모델을 추가하거나 삭제한 뒤에는 Copilot CLI를 다시 실행하세요.

[Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 이상을 `uv tool install mistral-vibe`로 설치한 뒤 `omlx launch vibe`에서 로컬 모델을 선택하거나 `omlx launch vibe --model <model-id>`로 지정할 수 있습니다. 제공자, 모델, API 키 참조, 컨텍스트 창 설정은 해당 프로세스의 `VIBE_*` 환경 변수로 전달됩니다. 기존 `config.toml`, `VIBE_HOME`, 도구 권한 및 클라우드 설정은 유지됩니다. Vibe에 넘길 인수는 `--` 뒤에 적습니다. 예를 들어 세션을 재개할 때는 `omlx launch vibe --model <model-id> -- --resume`을 실행합니다.

### 성능 벤치마크

관리자 패널에서 원클릭 벤치마크를 실행합니다. 프리필(PP) 및 토큰 생성(TG) 초당 토큰 수를 측정하며, 실제 성능 수치를 위한 부분 프리픽스 캐시 히트 테스트도 포함합니다.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX 벤치마크 도구" width="720">
</p>

### macOS 메뉴 바 앱

네이티브 Swift / SwiftUI 메뉴 바 앱 (Electron이 아닙니다!). 터미널 없이 서버를 시작, 중지, 모니터링합니다. 서빙 통계 (재시작해도 유지됨), 크래시 시 자동 재시작, 빌트인 자동 업데이트를 포함합니다.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX 메뉴 바 통계" width="400">
</p>

### API 호환성

OpenAI 및 Anthropic API를 그대로 대체합니다. 스트리밍 사용량 통계 (`stream_options.include_usage`), llama.cpp 방식 prefill 진행률 (`return_progress`), Anthropic adaptive thinking, 비전 입력 (base64, URL)을 지원합니다.

| 엔드포인트 | 설명 |
|----------|------|
| `POST /v1/chat/completions` | 채팅 완성 (스트리밍) |
| `POST /v1/completions` | 텍스트 완성 (스트리밍) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | 텍스트 임베딩 |
| `POST /v1/rerank` | 문서 리랭킹 |
| `POST /v1/systemone` | Decision 모델 또는 채팅 모델의 타입별 판단 (TypeSafe System One) |
| `GET /v1/models` | 사용 가능한 모델 목록 |
| `GET /v1/models/{model_id}` | 모델 하나 조회 |
| `POST /tokenize`, `POST /detokenize` | vLLM 호환 토크나이저 API (`/v1` 경로도 지원) |

설정, 모델, 다운로드, 양자화, 벤치마크를 다루는 관리자 API는 메인 API 키를 Bearer 토큰으로 받으며 headless 모드에서도 동작합니다. [Admin API](docs/admin-api.md)를 참고하세요.

### Tool calling & 구조화된 출력

mlx-lm에서 사용 가능한 모든 함수 호출 형식, JSON 스키마 검증, MCP 도구 통합을 지원합니다. Tool calling은 모델의 채팅 템플릿이 `tools` 파라미터를 지원해야 합니다. 다음 모델 패밀리가 mlx-lm의 내장 도구 파서를 통해 자동 감지됩니다:

| 모델 패밀리 | 형식 |
|---|---|
| Llama, Qwen, DeepSeek 등 | JSON `<tool_call>` |
| Qwen3.5 시리즈 | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

위에 나열되지 않은 모델도 채팅 템플릿이 `tools`를 허용하고 출력이 인식 가능한 `<tool_call>` XML 형식을 사용하면 작동할 수 있습니다. Tool calling이 포함된 스트리밍에서는 알려진 tool call 제어 마크업을 사용자에게 노출하지 않으면서 어시스턴트 텍스트를 점진적으로 전송합니다. 구조화된 tool call은 해당 턴의 생성이 끝난 뒤 파싱하여 전송합니다.

## 모델

`--model-dir`을 MLX 형식 모델 하위 디렉토리가 포함된 디렉토리로 지정합니다. 2단계 구조 폴더 (예: `mlx-community/model-name/`)도 지원됩니다.

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

모델은 유형별로 자동 감지됩니다. 관리자 대시보드에서 직접 모델을 다운로드할 수도 있습니다.

| 유형 | 모델 |
|------|------|
| LLM | [mlx-lm](https://github.com/ml-explore/mlx-lm)이 지원하는 모든 모델 |
| VLM | Qwen3.5 시리즈, GLM-4V, Pixtral 및 기타 [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) 모델 |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| 임베딩 | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2, Jina Embeddings v5 omni |
| 리랭커 | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge), autotrust JEV (JEV-27B, JEV-9B) |

autotrust JEV 번들은 LoRA 어댑터를 병합하지 않고 적용하므로 oQ로 양자화한 베이스 모델에서도 동작합니다. JEV-9B는 oQ5 이상에서 원래 정확도에 가장 가깝습니다.

## CLI 설정

```bash
# 관리형 백그라운드 서버 (macOS 앱 또는 Homebrew 설치)
omlx start
omlx stop
omlx restart

# 기본 설정으로 시작 (메모리 가드 티어 = balanced, 관리자 UI에서 관리)
omlx serve --model-dir ~/models

# 시작 시 메모리 가드 티어 선택
omlx serve --model-dir ~/models --memory-guard safe

# 메모리 가드 상한을 GB 단위로 직접 지정
omlx serve --model-dir ~/models --memory-guard-gb 48

# KV 블록용 SSD 캐시 활성화
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# 메모리 내 Hot 캐시 크기 설정
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# 최대 동시 요청 수 조정 (기본값: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# MCP 도구 사용
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace 미러 엔드포인트 (접속이 제한된 지역용)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API 키 인증
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost 전용: 관리자 패널 전체 설정에서 검증 건너뛰기

# 웹 UI 없이 추론·관리자 API만 실행 (설정에 저장되지 않음)
omlx serve --model-dir ~/models --headless
```

모든 설정은 `/admin`의 웹 관리자 패널에서도 설정할 수 있습니다. 설정은 `~/.omlx/settings.json`에 저장되며, CLI 플래그가 우선합니다.

<details>
<summary>아키텍처</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (멀티 모델, LRU 언로드, TTL, 수동 로드/언로드)
    │   ├── BatchedEngine (LLM, 연속 배칭)
    │   ├── VLMEngine (비전-언어 모델)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (전체 메모리 제한, TTL 체크)
    │
    ├── Scheduler (FCFS, 설정 가능한 동시 처리 수)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, 블록 기반, CoW, 프리픽스 공유)
        ├── Hot Cache (메모리 캐시, write-back)
        └── PagedSSDCacheManager (SSD Cold 캐시, safetensors 형식)
```

</details>

## 개발

### 빌드 명령

| 명령 | 하는 일 |
|---|---|
| `make install` | 서버와 웹 UI를 editable 모드로 설치한 뒤 네이티브 커스텀 커널까지 빌드 |
| `make install-no-kernels` | 커널 없이 같은 설치 (전체 Xcode가 없는 환경용) |
| `make mcp` | MCP (Model Context Protocol) 지원 추가 |
| `make dev` | `make install`과 같고 개발 도구 포함 (`make dev-no-kernels`는 커널 제외) |
| `make kernels` | 기존 네이티브 커스텀 커널 빌드를 지우고 다시 컴파일한 뒤 모두 로드되는지 확인 |
| `make web` | 웹 UI CSS를 다시 빌드하고 번역 파일을 정규화 |
| `make app` | 네이티브 커스텀 커널을 새로 컴파일해 포함한 `oMLX.app` 스테이징 |

네이티브 커스텀 커널 빌드에는 Metal 툴체인이 포함된 전체 Xcode가 필요합니다(`xcodebuild -downloadComponent MetalToolchain`).

### CLI 서버

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest -m "not slow"
```

### 웹 UI

웹 관리자 UI는 `apps/omlx-web/`에 있고 같은 패키지에 포함되어 `make dev`로 함께 설치됩니다. 템플릿, JavaScript, 번역을 수정한 뒤에는 `make web`으로 CSS를 다시 빌드하고 번역 파일을 정규화하세요.

### macOS 앱

네이티브 SwiftUI 앱은 `apps/omlx-mac/`에 있습니다. Xcode 26.5+, Python 3.11+가 필요합니다. venvstacks는 dev 의존성으로 선언되어 있어 `make dev` (또는 `uv sync --dev`)로 핀된 버전이 설치됩니다. 호스트 전역 도구 러너를 선호하면 `uvx venvstacks` 또는 `pipx run venvstacks` 로도 동작합니다.

```bash
# 실행 가능한 oMLX.app 스테이징 (xcodebuild + venvstacks Python 레이어 + 네이티브 커널 + ad-hoc 서명)
make app

# 결과는 apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# venvstacks 강제 재빌드 (그 외에는 fingerprint 로 캐시됨)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

첫 cold 빌드는 10–20분 소요됩니다 (venvstacks Python 레이어 어셈블리). 이후 빌드는 `packaging/_export/` 캐시를 재사용해 약 4분에 끝납니다. 레이어 구성은 [packaging/README.md](packaging/README.md), Swift 소스는 [apps/omlx-mac/](apps/omlx-mac/) 를 참조하세요.

## 기여하기

기여를 환영합니다! 자세한 내용은 [기여 가이드](docs/CONTRIBUTING.md)를 참조하세요.

- 버그 수정 및 개선
- 성능 최적화
- 문서 개선

## 라이선스

[Apache 2.0](LICENSE)

## 감사의 말

- [MLX](https://github.com/ml-explore/mlx)와 [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Apple Silicon에서의 비전-언어 모델 추론
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX는 vllm-mlx v0.1.0에서 시작하여 멀티 모델 서빙, 계층형 KV 캐시, 페이지드 캐시를 완전 지원하는 VLM, 관리자 패널, macOS 메뉴 바 앱으로 크게 발전했습니다
- [venvstacks](https://venvstacks.lmstudio.ai) - macOS 앱 번들을 위한 포터블 Python 환경 레이어링
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Apple Silicon을 위한 임베딩 모델 지원
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Apple Silicon에서의 블록 디퓨전 speculative decoding
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP의 verify-shape Metal 커널은 Youssof Altoukhi의 MTPLX를 기반으로 하며, depth-k 파이프라인도 여기서 영감을 받았습니다
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN·QSA 커널(하나는 mlx-serve의 mlxfast-challenge 포팅)과 Linux 헬퍼의 expert 커널·MLX CUDA 패치는 mlx-serve의 MIT 라이선스 코드를 바탕으로 수정되었습니다
- [TensorFold](https://github.com/ashhart/TensorFold) - Linux 헬퍼의 MiniMax M3·GLM-5.3·Qwen3.8 Flash-Next sparse attention·Gated DeltaNet CUDA 커널은 TensorFold의 Apache-2.0 커널을 바탕으로 수정되었습니다
- [SiliconScope](https://github.com/kennss/SiliconScope) - 메뉴 바 통계의 디자인과 렌더링 방식은 Kennt Kim의 SiliconScope에서 가져왔으며, 에너지 효율적인 리렌더 게이팅도 여기서 영감을 받았습니다
- [m5gpu](https://github.com/beamivalice/m5gpu) - GPU 전력 제한은 beamivalice의 m5gpu가 정리한 AGX GPU 전력 목표값(`SetMaxGPUAbsolutePower`와 `AbsoluteTarget`, 해제값 `-1000`)을 사용합니다
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts의 파이프라인 디코드 루프는 Stéphane Busso의 ming-tts-serve 설계를 따르며, fused DiT 커널은 ming-tts-serve의 MIT 라이선스 `ming_fused.zig`에서 가져왔습니다
