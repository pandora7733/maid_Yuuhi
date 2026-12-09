# -*- coding: utf-8 -*-
"""API 키를 프로젝트 루트의 `.env` 파일에서 읽습니다.

`.env` 예시 (`.env.example`를 복사해서 사용):

    NVIDIA_API_KEY=nvapi-첫번째키
    NVIDIA_API_KEY_2=nvapi-두번째키
    NVIDIA_API_KEY_3=nvapi-세번째키      # 키는 몇 개든 됩니다. 넣은 만큼 자동으로 인식

- `NVIDIA_API_KEY`, `NVIDIA_API_KEY_2`, `NVIDIA_API_KEY_3`, ... 처럼 이름 뒤에 숫자를 붙이면 모두 찾습니다.
  번호가 중간에 비어도(예: 1, 2, 5) 괜찮습니다.
- 한 줄에 쉼표로 여러 개를 넣어도 됩니다: `NVIDIA_API_KEYS=nvapi-aaa,nvapi-bbb`
- 터미널에서 `export NVIDIA_API_KEY=...`로 넣은 값이 있으면 `.env`보다 그쪽을 우선합니다.
- 비어 있거나 예시 값(`nvapi-...`, `your-key` 등)인 줄은 무시하고, 같은 키가 두 번 있으면 한 번만 씁니다.

외부 패키지(python-dotenv) 없이 동작합니다.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV = ROOT / ".env"
_PLACEHOLDER = re.compile(r"^(nvapi-\.\.\.|nvapi-x+|your[-_ ]?(api[-_ ]?)?key.*|<.*>|\.\.\.|changeme)$", re.I)


def parse_env(text: str) -> dict[str, str]:
    """`KEY=VALUE` 줄들을 사전으로. `#` 주석, 빈 줄, `export ` 앞머리, 따옴표를 처리합니다."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()   # 따옴표 없는 값 뒤의 주석
        out[key] = val
    return out


def load_env(path: Path | str | None = None, override: bool = False) -> dict[str, str]:
    """`.env`를 읽어 os.environ에 넣고, 읽은 값을 돌려줍니다. 파일이 없으면 빈 사전."""
    p = Path(path) if path else DEFAULT_ENV
    if not p.is_file():
        return {}
    vals = parse_env(p.read_text(encoding="utf-8"))
    for k, v in vals.items():
        if override or k not in os.environ:
            os.environ[k] = v
    return vals


def _usable(v: str | None) -> bool:
    return bool(v) and not _PLACEHOLDER.match(v.strip())


def collect_keys(prefix: str = "NVIDIA_API_KEY", env: dict[str, str] | None = None) -> list[str]:
    """`PREFIX`, `PREFIX_2`, `PREFIX_3`, ... 와 `PREFIX + 'S'`(쉼표 목록)에서 키를 모아 순서대로 돌려줍니다."""
    env = dict(os.environ) if env is None else env
    numbered: list[tuple[int, str]] = []
    pat = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")
    for name, val in env.items():
        m = pat.match(name)
        if m:
            numbered.append((int(m.group(1) or 1), val))
    numbered.sort(key=lambda t: t[0])
    vals = [v for _, v in numbered]
    vals += (env.get(prefix + "S") or "").split(",")
    keys: list[str] = []
    for v in vals:
        v = v.strip()
        if _usable(v) and v not in keys:
            keys.append(v)
    return keys


def mask(key: str) -> str:
    """로그에 찍을 때 쓰는 가린 키 (앞 6자 + 끝 4자)."""
    return key[:6] + "…" + key[-4:] if len(key) > 12 else "***"


def resolve_keys(key_files: str | None = None, env_names: str | None = None,
                 prefix: str = "NVIDIA_API_KEY", env_path: Path | str | None = None) -> list[str]:
    """스크립트들이 공통으로 쓰는 키 찾기 순서.

    1. `--key-files` (예전 방식, 파일마다 키 한 줄)
    2. `--api-key-env` 로 이름을 직접 지정한 환경 변수들
    3. `.env` + 환경 변수에서 `PREFIX`, `PREFIX_2`, ... 자동 인식
    """
    if key_files:
        keys = []
        for f in key_files.split(","):
            fp = Path(os.path.expanduser(f.strip()))
            if not fp.is_file():
                raise FileNotFoundError(f"키 파일이 없습니다: {fp}")
            keys.append(fp.read_text(encoding="utf-8").strip())
        return [k for k in keys if _usable(k)]
    load_env(env_path)
    if env_names:
        keys = [os.environ.get(n.strip(), "") for n in env_names.split(",")]
        return [k for k in dict.fromkeys(keys) if _usable(k)]
    return collect_keys(prefix)
