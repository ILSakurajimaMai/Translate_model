import os
import argparse
import random
from pathlib import Path
from typing import List, Dict


def read_lines(p: Path) -> List[str]:
    try:
        return p.read_text(encoding="utf-8").splitlines(keepends=True)
    except UnicodeDecodeError:
        # Thử mở kiểu "thô" nếu không phải utf-8
        return p.read_bytes().decode(errors="ignore").splitlines(keepends=True)


def write_lines(p: Path, lines: List[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(lines), encoding="utf-8")


def choose_indices(
    n: int, ratio: float, by_first: bool, rng: random.Random
) -> List[int]:
    k = max(1, int(n * ratio)) if n > 0 else 0
    if by_first:
        return list(range(k))
    return rng.sample(range(n), k) if k < n else list(range(n))


def group_by_stem(files: List[Path]) -> Dict[str, List[Path]]:
    """
    Gom nhóm theo stem trong CÙNG một thư mục.
    Ví dụ: train.en, train.vi, train.de -> chung stem 'train'
    Những file chỉ có một mình vẫn thành một nhóm riêng.
    """
    groups: Dict[str, List[Path]] = {}
    for f in files:
        if not f.is_file():
            continue
        # Bỏ qua những file nhị phân phổ biến
        if f.suffix.lower() in {
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".zip",
            ".tar",
            ".gz",
            ".bz2",
        }:
            # Với file binary, ta chỉ copy nguyên file (không cắt 20%)
            groups.setdefault(f.name, []).append(f)  # dùng tên đầy đủ làm "stem" riêng
            continue
        stem = (
            f.stem
        )  # chỉ bỏ phần mở rộng cuối cùng (hợp với *.en, *.vi, *.txt, *.bpe, v.v.)
        groups.setdefault(stem, []).append(f)
    return groups


def process_dir(
    in_dir: Path, out_dir: Path, ratio: float, by_first: bool, rng: random.Random
) -> None:
    # Lấy tất cả file trực tiếp trong in_dir
    files = [p for p in in_dir.iterdir() if p.is_file()]
    groups = group_by_stem(files)

    for stem, paths in groups.items():
        # Nếu nhóm là file nhị phân (đặt key = tên đầy đủ), copy nguyên xi
        if (
            len(paths) == 1
            and paths[0].name == stem
            and paths[0].suffix.lower()
            in {".png", ".jpg", ".jpeg", ".gif", ".zip", ".tar", ".gz", ".bz2"}
        ):
            src = paths[0]
            dst = out_dir / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            print(f"[COPY] {src} -> {dst}")
            continue

        # Đọc nội dung từng file văn bản
        contents = [read_lines(p) for p in paths]
        lengths = [len(x) for x in contents]
        # Kiểm tra độ dài đồng bộ trong nhóm (nên bằng nhau cho corpora song ngữ)
        if len(set(lengths)) != 1:
            # Không đồng bộ: xử lý từng file độc lập để an toàn
            for p, lines in zip(paths, contents):
                idx = choose_indices(len(lines), ratio, by_first, rng)
                out_lines = [lines[i] for i in idx]
                out_path = out_dir / p.name
                write_lines(out_path, out_lines)
                print(
                    f"[SPLIT✳] {p} -> {out_path} ({len(out_lines)}/{len(lines)})  (không đồng bộ nhóm)"
                )
        else:
            n = lengths[0]
            idx = choose_indices(n, ratio, by_first, rng)
            for p, lines in zip(paths, contents):
                out_lines = [lines[i] for i in idx]
                out_path = out_dir / p.name
                write_lines(out_path, out_lines)
                print(f"[SPLIT] {p} -> {out_path} ({len(out_lines)}/{n})")

    # Đệ quy cho các thư mục con
    for child in in_dir.iterdir():
        if child.is_dir():
            process_dir(child, out_dir / child.name, ratio, by_first, rng)


def main():
    ap = argparse.ArgumentParser(
        description="Create a smaller dataset (e.g., 20%) and preserve folder structure."
    )
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument(
        "--ratio", type=float, default=0.2, help="fraction to keep, e.g., 0.2 for 20%"
    )
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument(
        "--by-first",
        action="store_true",
        help="take the first N% instead of random sample",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    in_dir = args.input_dir
    out_dir = args.output_dir

    if not in_dir.exists() or not in_dir.is_dir():
        raise SystemExit(f"Input dir not found: {in_dir}")

    process_dir(in_dir, out_dir, args.ratio, args.by_first, rng)
    print("\n✓ Done. Output:", out_dir.resolve())


if __name__ == "__main__":
    main()
