# -*- coding: utf-8 -*-
"""원본 텍스트 → 정제 → token화 → data/tokens/<소스>/{train,val}.bin

  - 파일(unit) 하나씩 처리하고 처리가 끝나면 커밋합니다(state.json).
    중간에 꺼져도 다시 실행하면 마지막 커밋 지점부터 이어 갑니다.
  - HF 원본 파일은 처리 후 바로 지워 디스크를 아낍니다.
  - 문서는 batch 단위로만 메모리에 두므로 RAM 사용량이 일정합니다.

실행: python scripts/prepare_data.py [--sources fineweb2_ko wiki_ko dialog_local]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from kogpt import config as C  # noqa: E402
from kogpt.checkpoint import disk_free_bytes  # noqa: E402
from kogpt.data import (TokenBinWriter, atomic_write_json, fetch_unit, iter_unit_docs,  # noqa: E402
                        list_units, read_json, release_unit)
from kogpt.text_clean import doc_hash, is_val_doc, normalize, passes_filter  # noqa: E402
from kogpt.tokenizer import EOT, load_tokenizer, special_id, tokenizer_fingerprint  # noqa: E402

ENCODE_BATCH = 2000
PROGRESS_EVERY_DOCS = 200_000  # 파일 하나가 수백만 문서라, 중간 진행 상황을 이 간격으로 출력
MIN_FREE_DISK_GB = 10


def process_source(name: str, src: dict, tok, tok_fp: str, out_root: Path, cache_dir: Path,
                   limit_tokens: int | None) -> None:
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state = read_json(state_path, {"tokenizer_fp": tok_fp, "done_units": [], "train_tokens": 0,
                                   "val_tokens": 0, "docs": 0, "filtered": 0, "dups": 0, "finished": False})
    if state["tokenizer_fp"] != tok_fp:
        raise SystemExit(f"{out_dir}는 다른 tokenizer로 만든 데이터입니다. 폴더를 지우고 다시 실행하세요.")
    max_tokens = limit_tokens or src.get("max_tokens")
    if state["finished"]:
        print(f"[{name}] 이미 완료됨 (train {state['train_tokens']:,} tokens)")
        return

    units = list_units(src)
    if not units:
        print(f"[{name}] 원본 파일이 없어 건너뜁니다. ({src.get('dir', src.get('repo_id'))})")
        return
    todo = [u for u in units if u not in state["done_units"]]
    print(f"[{name}] 파일 {len(units)}개 중 {len(todo)}개 남음, 지금까지 train {state['train_tokens']:,} tokens")

    eot = special_id(tok, EOT)
    seen: set[int] = set()  # 중복 제거용 (dedup=True 소스만; 재시작하면 초기화됨)
    train_w = TokenBinWriter(out_dir / "train.bin", state["train_tokens"])
    val_w = TokenBinWriter(out_dir / "val.bin", state["val_tokens"])
    try:
        for unit in todo:
            if disk_free_bytes(out_root) < MIN_FREE_DISK_GB * 2**30:
                raise SystemExit(f"디스크 여유가 {MIN_FREE_DISK_GB}GB 미만입니다. 공간을 확보한 뒤 다시 실행하세요.")
            t0 = time.time()
            path = fetch_unit(src, unit, cache_dir)
            u_docs = u_filtered = u_dups = 0
            batch: list[str] = []
            reached = False

            def flush_batch():
                nonlocal batch
                if not batch:
                    return
                encs = tok.encode_batch(batch)
                parts: dict[bool, list[np.ndarray]] = {True: [], False: []}
                for text, enc in zip(batch, encs):
                    ids = np.empty(len(enc.ids) + 1, dtype=np.uint16)
                    ids[:-1] = enc.ids
                    ids[-1] = eot  # 문서 끝 표시
                    parts[is_val_doc(text, C.VAL_PER_MILLE)].append(ids)
                if parts[False]:
                    train_w.write(np.concatenate(parts[False]))
                if parts[True]:
                    val_w.write(np.concatenate(parts[True]))
                batch = []

            for raw in iter_unit_docs(src, path):
                text = normalize(raw)
                if not passes_filter(text, src["min_chars"], src["min_hangul_ratio"]):
                    u_filtered += 1
                    continue
                if src.get("dedup"):
                    h = doc_hash(text)
                    if h in seen:
                        u_dups += 1
                        continue
                    seen.add(h)
                batch.append(text)
                u_docs += 1
                if len(batch) >= ENCODE_BATCH:
                    flush_batch()
                    if u_docs % PROGRESS_EVERY_DOCS < ENCODE_BATCH:
                        el = time.time() - t0
                        print(f"[{name}]   … {unit}: 문서 {u_docs:,} | 누적 train {train_w.n_tokens:,} tokens | "
                              f"{u_docs / el:,.0f} 문서/초 | 여유 RAM {psutil.virtual_memory().available / 2**30:.1f}GB",
                              flush=True)
                    if max_tokens and train_w.n_tokens >= max_tokens:
                        reached = True
                        break
            flush_batch()

            # ---- 커밋: 데이터를 디스크에 확실히 쓴 다음 상태 파일을 갱신 ----
            train_w.flush()
            val_w.flush()
            state["train_tokens"] = train_w.n_tokens
            state["val_tokens"] = val_w.n_tokens
            state["docs"] += u_docs
            state["filtered"] += u_filtered
            state["dups"] += u_dups
            state["done_units"].append(unit)
            if reached or (max_tokens and train_w.n_tokens >= max_tokens):
                state["finished"] = True
            atomic_write_json(state_path, state)
            release_unit(src, unit, cache_dir)

            ram = psutil.virtual_memory().available / 2**30
            print(f"[{name}] {unit}: 문서 {u_docs:,} (필터 {u_filtered:,}, 중복 {u_dups:,}) | "
                  f"누적 train {train_w.n_tokens:,} / val {val_w.n_tokens:,} tokens | "
                  f"{time.time() - t0:.0f}초 | 여유 RAM {ram:.1f}GB", flush=True)
            if state["finished"]:
                print(f"[{name}] 목표 token 수({max_tokens:,})에 도달해 종료합니다.")
                break
        else:
            state["finished"] = True
            atomic_write_json(state_path, state)
    except KeyboardInterrupt:
        print(f"\n[{name}] 중단됨. 다시 실행하면 마지막으로 완료한 파일 다음부터 이어 갑니다.")
        raise
    finally:
        train_w.close()
        val_w.close()

    print(f"[{name}] 완료: train {state['train_tokens']:,} / val {state['val_tokens']:,} tokens, "
          f"문서 {state['docs']:,}개")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "tokens"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--limit-tokens", type=int, default=None, help="시험용: 소스별 train token 상한")
    args = ap.parse_args(argv)

    tok = load_tokenizer(args.tokenizer)
    tok_fp = tokenizer_fingerprint(args.tokenizer)
    names = args.sources or list(C.DATA_SOURCES)
    for n in names:
        process_source(n, C.DATA_SOURCES[n], tok, tok_fp, Path(args.out), Path(args.cache_dir), args.limit_tokens)


if __name__ == "__main__":
    main()
