# -*- coding: utf-8 -*-
"""hf_export/ 의 모델 폴더를 Hugging Face Hub에 올립니다.

    python scripts/upload_hf.py                                   # hf_export/ 아래 모든 폴더, 비공개로
    python scripts/upload_hf.py hf_export/yuuhi-0.11b --public    # 하나만, 공개로

토큰은 `.env`의 HF_TOKEN(Write 권한, https://huggingface.co/settings/tokens)에서 읽습니다.
없으면 `hf auth login`으로 저장해 둔 로그인 정보를 씁니다.

- 저장소 이름은 폴더 이름과 같습니다: <내 계정>/<폴더 이름>
- 이미 있는 저장소면 공개 여부는 바꾸지 않고 파일만 새로 올립니다 (바뀐 파일만 전송).
- README.md 안의 {{HF_USER}}는 실제 계정 이름으로 바꿔서 올립니다.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kogpt.api_keys import load_env  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="올릴 폴더들 (기본: hf_export/ 아래 전부)")
    ap.add_argument("--public", action="store_true", help="새 저장소를 공개로 만듦 (기본: 비공개)")
    ap.add_argument("--user", default=None, help="계정 대신 조직(organization) 이름으로 올릴 때")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi

    load_env()
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        me = api.whoami()["name"]
    except Exception:
        print("[중단] Hugging Face 로그인 정보가 없습니다. .env에 HF_TOKEN=hf_... 를 넣거나 `hf auth login`을 실행하세요.")
        return 2
    owner = args.user or me
    folders = [Path(f) for f in args.folders] or sorted(p for p in (ROOT / "hf_export").iterdir() if p.is_dir())
    for d in folders:
        if not (d / "config.json").is_file() or not (d / "README.md").is_file():
            print(f"[건너뜀] {d}: config.json 또는 README.md가 없습니다. 먼저 scripts/export_hf.py를 실행하세요.")
            continue
        repo = f"{owner}/{d.name}"
        url = api.create_repo(repo, private=not args.public, exist_ok=True, repo_type="model")
        card = (d / "README.md").read_text(encoding="utf-8").replace("{{HF_USER}}", owner)
        with tempfile.TemporaryDirectory() as tmp:
            card_path = Path(tmp) / "README.md"
            card_path.write_text(card, encoding="utf-8")
            api.upload_folder(repo_id=repo, folder_path=str(d), ignore_patterns=["README.md"],
                              commit_message="Upload model")
            api.upload_file(repo_id=repo, path_or_fileobj=str(card_path), path_in_repo="README.md",
                            commit_message="Update model card")
        private = api.model_info(repo).private
        print(f"[완료] {url} ({'비공개' if private else '공개'})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
