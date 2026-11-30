"""Shared cluedata index format, builder, and whole-word lookup."""

import json
import mmap
import os
import re
import shutil
import struct
import sys
import tempfile
import uuid
from array import array
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from itertools import islice, repeat
from pathlib import Path
from typing import Any, BinaryIO, Callable

import numpy as np


DEFAULT_DATA = Path(__file__).parent / "data" / "cluedata"
DEFAULT_INDEX = Path(__file__).parent / "data" / "index"
WORD = re.compile(rb"[a-z0-9]+")
# An -j part: one or more words separated by single spaces.
ADJACENT_PART = rb"[A-Za-z0-9]+(?: [A-Za-z0-9]+)*"
ADJACENT_QUERY = re.compile(
    rb"[A-Za-z0-9]+ [A-Za-z0-9]+|" + ADJACENT_PART + rb"," + ADJACENT_PART)
ADJACENT_FILE_QUERY = re.compile(ADJACENT_PART + rb"," + ADJACENT_PART)
EXACT_QUERY = re.compile(rb"[A-Za-z0-9]+(?: [A-Za-z0-9]+)?")
EXACT_FILE_QUERY = re.compile(rb"[A-Za-z0-9]+(?:,[A-Za-z0-9]+)?")
FORMAT_VERSION = 5
U32_MAX = np.iinfo(np.uint32).max
ADJACENT_CHUNK = 65536
# Bytes allowed in a lowercased -f -j query chunk: [a-z0-9], comma, newline.
ADJACENT_BYTES = np.zeros(256, dtype=bool)
ADJACENT_BYTES[np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789,\n",
                             dtype=np.uint8)] = True


def clean_words(text: bytes) -> list[bytes]:
    """Apply make-index's ASCII word boundaries and apostrophe deletion."""
    return WORD.findall(text.replace(b"'", b"").lower())


def adjacent_runs(query_line: bytes, separator: bytes, forward: bool
                  ) -> list[tuple[bytes, ...]]:
    """Return the word runs an -j query line matches, or [] if malformed.

    The line has two parts split on separator, and each part has words
    split on single spaces. The runs are the first part's words followed by
    the second's and, unless forward, the second's followed by the first's.
    """
    parts = query_line.lower().split(separator)
    if len(parts) != 2:
        return []
    first, second = (tuple(part.split(b" ")) for part in parts)
    return [first + second] if forward else [first + second, second + first]


def contains_run(words: list[bytes], run: tuple[bytes, ...]) -> bool:
    """Return whether run occurs as consecutive words in words."""
    size = len(run)
    return any(tuple(words[i : i + size]) == run
               for i in range(len(words) - size + 1))


def run_bigram_keys(run: tuple[bytes, ...], word_ids: dict[bytes, int]
                    ) -> list[int]:
    """Return the bigram keys of each pair of consecutive words in run."""
    return [bigram_key(word_ids[first], word_ids[second])
            for first, second in zip(run, run[1:])]


def bigram_key(first: int, second: int) -> int:
    return first << 32 | second


def pair_table(word_count: int, clue_word_counts: np.ndarray,
               clue_len: np.ndarray, clue_distinct_ids: np.ndarray,
               adjacent_keys: np.ndarray, adjacent_clues: np.ndarray
               ) -> dict[str, np.ndarray]:
    """Return the pair table arrays build() writes.

    clue_word_counts holds each clue's clean_words count. clue_distinct_ids
    holds each clue's distinct word ids, ascending, clue_len[c] of them for
    clue c. adjacent_keys holds each clue's distinct unordered pairs of
    differing consecutive words, as bigram_key(lower, higher), and
    adjacent_clues the clue of each. A pair is every two distinct word ids
    sharing a clue, keyed by its lower id through pair_start; its columns
    are the clues holding both (together), the fewest words in one
    (min_words), those with the two consecutive (adjacent), those of them
    of at most three words (adjacent_short) and those that are the two
    words and nothing else (exact).
    """
    starts = np.concatenate(([0], np.cumsum(clue_len, dtype=np.int64)))
    keys_parts = []
    words_parts = []
    for n in range(2, int(clue_len.max(initial=0)) + 1):
        clues = np.nonzero(clue_len == n)[0]
        if len(clues) == 0:
            continue
        rows = clue_distinct_ids[starts[clues][:, None] + np.arange(n)[None, :]]
        first, second = np.triu_indices(n, 1)
        keys_parts.append((rows[:, first] << 32 | rows[:, second]).ravel())
        words_parts.append(np.repeat(clue_word_counts[clues], len(first)))
    keys = np.concatenate(keys_parts or [np.zeros(0, np.int64)])
    words = np.concatenate(words_parts or [np.zeros(0, np.int64)])
    order = np.lexsort((words, keys))
    keys = keys[order]
    words = words[order]
    first = np.concatenate(([True], keys[1:] != keys[:-1]))
    pairs = keys[first]
    starts_at = np.nonzero(first)[0]
    together = np.diff(np.concatenate((starts_at, [len(keys)])))
    min_words = words[first]

    slot = np.searchsorted(pairs, adjacent_keys)
    if len(slot) and (slot.max() >= len(pairs)
                      or (pairs[slot] != adjacent_keys).any()):
        raise ValueError("an adjacent pair that shares no clue")
    adjacent_lengths = clue_word_counts[adjacent_clues]
    adjacent = np.bincount(slot, minlength=len(pairs))
    adjacent_short = np.bincount(slot[adjacent_lengths <= 3],
                                 minlength=len(pairs))
    exact = np.bincount(slot[adjacent_lengths == 2], minlength=len(pairs))
    for name, values, dtype in (("adjacent", adjacent, np.uint16),
                                ("adjacent_short", adjacent_short, np.uint16),
                                ("exact", exact, np.uint8),
                                ("min_words", min_words, np.uint8)):
        if values.max(initial=0) > np.iinfo(dtype).max:
            raise ValueError(f"pair {name} count too large for {dtype.__name__}")

    lower = pairs >> 32
    pair_start = np.zeros(word_count + 1, dtype=np.uint32)
    np.cumsum(np.bincount(lower, minlength=word_count), out=pair_start[1:])
    return {
        "pair_start": pair_start,
        "pair_high": (pairs & U32_MAX).astype("<u4"),
        "pair_together": together.astype("<u4"),
        "pair_adjacent": adjacent.astype("<u2"),
        "pair_adjacent_short": adjacent_short.astype("<u2"),
        "pair_min_words": min_words.astype("u1"),
        "pair_exact": exact.astype("u1"),
    }


def read_u32(data: mmap.mmap, offset: int) -> int:
    if offset + 4 > len(data):
        raise ValueError(f"truncated cluedata at byte {offset}")
    return struct.unpack_from("<I", data, offset)[0]


def scan(data: mmap.mmap):
    """Yield (clue number, record offset, clue bytes, refs offset, ref count)."""
    offset = 4
    answer_count = read_u32(data, 0)
    for _ in range(answer_count):
        if offset >= len(data):
            raise ValueError(f"truncated answer at byte {offset}")
        offset += 1 + data[offset]
        if offset > len(data):
            raise ValueError("truncated answer section")
    clue_count = read_u32(data, offset)
    offset += 4
    for clue_id in range(clue_count):
        record_offset = offset
        if offset >= len(data):
            raise ValueError(f"truncated clue at byte {offset}")
        length = data[offset]
        clue = data[offset + 1 : offset + 1 + length]
        offset += 1 + length
        ref_count = read_u32(data, offset)
        offset += 4
        if offset + 4 * ref_count > len(data):
            raise ValueError(f"truncated references at byte {offset}")
        yield clue_id, record_offset, clue, offset, ref_count
        offset += 4 * ref_count


def answers_from_data(data: mmap.mmap) -> list[bytes]:
    offset = 4
    answers = []
    for _ in range(read_u32(data, 0)):
        length = data[offset]
        answers.append(data[offset + 1 : offset + 1 + length])
        offset += 1 + length
    return answers


def build(data_path: Path, index_path: Path, replace: bool = False) -> None:
    if index_path.exists():
        if not replace:
            raise ValueError(f"index already exists: {index_path}; use --replace")
        if (not index_path.is_dir() or index_path.is_symlink()
                or not (index_path / "metadata.json").is_file()):
            raise ValueError(f"refusing to replace a non-index directory: {index_path}")
    source_stat = data_path.stat()
    with data_path.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        counts: dict[bytes, int] = {}
        clue_count = ref_count = 0
        for clue_id, _, clue, _, nrefs in scan(data):
            clue_count = clue_id + 1
            ref_count += nrefs
            for word in set(clean_words(clue)):
                counts[word] = counts.get(word, 0) + 1

        posting_count = sum(counts.values())
        if max(source_stat.st_size, clue_count, ref_count, posting_count) > U32_MAX:
            raise ValueError("cluedata is too large for uint32 index arrays")

        tokens = sorted(counts)
        word_ids = {word: i for i, word in enumerate(tokens)}
        starts = np.empty(len(tokens) + 1, dtype=np.uint32)
        starts[0] = 0
        np.cumsum(np.fromiter((counts[t] for t in tokens), dtype=np.uint64),
                  out=starts[1:])
        cursors = starts[:-1].copy()

        index_path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{index_path.name}.",
                                        dir=index_path.parent))
        try:
            clue_off = np.lib.format.open_memmap(
                staging / "clue_off.npy", mode="w+", dtype="<u4", shape=(clue_count,)
            )
            ref_start = np.lib.format.open_memmap(
                staging / "ref_start.npy", mode="w+", dtype="<u4",
                shape=(clue_count + 1,)
            )
            refs = np.lib.format.open_memmap(
                staging / "refs.npy", mode="w+", dtype="<u4", shape=(ref_count,)
            )
            postings = np.lib.format.open_memmap(
                staging / "postings.npy", mode="w+", dtype="<u4",
                shape=(posting_count,)
            )
            np.save(staging / "postings_start.npy", starts)
            (staging / "tokens.txt").write_bytes(b"\n".join(tokens) + b"\n")
            (staging / "answers.txt").write_bytes(
                b"\n".join(answers_from_data(data)) + b"\n"
            )

            next_ref = 0
            bigram_keys = array("Q")
            clue_word_counts = array("B")
            clue_distinct = array("I")
            clue_distinct_ids = array("I")
            adjacent_keys = array("Q")
            adjacent_clues = array("I")
            for clue_id, offset, clue, refs_offset, nrefs in scan(data):
                clue_off[clue_id] = offset
                ref_start[clue_id] = next_ref
                if nrefs:
                    refs[next_ref : next_ref + nrefs] = np.frombuffer(
                        data, dtype="<u4", count=nrefs, offset=refs_offset
                    )
                next_ref += nrefs
                words = clean_words(clue)
                ids = [word_ids[word] for word in words]
                distinct = sorted(set(ids))
                for word_id in distinct:
                    pos = cursors[word_id]
                    postings[pos] = clue_id
                    cursors[word_id] = pos + 1
                clue_word_counts.append(len(words))
                clue_distinct.append(len(distinct))
                clue_distinct_ids.extend(distinct)
                adjacent = set()
                for first, second in zip(ids, ids[1:]):
                    bigram_keys.append(bigram_key(first, second))
                    if first != second:
                        adjacent.add(bigram_key(min(first, second),
                                                max(first, second)))
                adjacent_keys.extend(adjacent)
                adjacent_clues.extend(repeat(clue_id, len(adjacent)))
            bigrams = np.unique(np.frombuffer(bigram_keys, dtype=np.uint64))
            np.save(staging / "bigrams.npy", bigrams)
            clue_word_array = np.frombuffer(clue_word_counts, dtype=np.uint8)
            np.save(staging / "clue_words.npy", clue_word_array)
            table = pair_table(
                len(tokens),
                clue_word_array.astype(np.int64),
                np.frombuffer(clue_distinct, dtype=np.uint32).astype(np.int64),
                np.frombuffer(clue_distinct_ids,
                              dtype=np.uint32).astype(np.int64),
                np.frombuffer(adjacent_keys, dtype=np.uint64).astype(np.int64),
                np.frombuffer(adjacent_clues, dtype=np.uint32).astype(np.int64))
            for name, values in table.items():
                np.save(staging / f"{name}.npy", values)
            ref_start[clue_count] = next_ref
            if not np.array_equal(cursors, starts[1:]):
                raise ValueError("postings count changed during build")
            for mapped in (clue_off, ref_start, refs, postings):
                mapped.flush()
            del clue_off, ref_start, refs, postings

            final_stat = data_path.stat()
            if (final_stat.st_size, final_stat.st_mtime_ns) != (
                source_stat.st_size, source_stat.st_mtime_ns
            ):
                raise ValueError("cluedata changed during build")
            metadata = {
                "version": FORMAT_VERSION,
                "source_size": source_stat.st_size,
                "source_mtime_ns": source_stat.st_mtime_ns,
                "clues": clue_count,
                "references": ref_count,
                "postings": posting_count,
                "words": len(tokens),
                "bigrams": len(bigrams),
                "pairs": len(table["pair_high"]),
            }
            (staging / "metadata.json").write_text(json.dumps(metadata) + "\n")
            if index_path.exists():
                backup = index_path.with_name(
                    f".{index_path.name}.old-{uuid.uuid4().hex}"
                )
                os.rename(index_path, backup)
                try:
                    os.rename(staging, index_path)
                except OSError:
                    os.rename(backup, index_path)
                    raise
                shutil.rmtree(backup)
            else:
                os.rename(staging, index_path)
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def intersect(small: np.ndarray, big: np.ndarray) -> np.ndarray:
    if not len(small) or not len(big):
        return small[:0]
    pos = np.searchsorted(big, small)
    valid = pos < len(big)
    return small[valid & (big[np.minimum(pos, len(big) - 1)] == small)]


def clues_with_all(ids: list[int], starts: list[int], postings: np.ndarray
                   ) -> np.ndarray:
    """Return the ids of clues that contain every word id in ids."""
    ids = sorted(ids, key=lambda i: starts[i + 1] - starts[i])
    matches = postings[starts[ids[0]] : starts[ids[0] + 1]]
    for word_id in ids[1:]:
        matches = intersect(
            matches, postings[starts[word_id] : starts[word_id + 1]])
        if not len(matches):
            break
    return matches


def in_sorted(keys: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Return a mask of which keys occur in the sorted array table."""
    # Looking up sorted keys walks table in order, which is much faster
    # than random lookups into a large table.
    order = np.argsort(keys)
    sorted_keys = keys[order]
    found = np.zeros(len(keys), dtype=bool)
    if len(table):
        pos = np.minimum(np.searchsorted(table, sorted_keys), len(table) - 1)
        found[order] = table[pos] == sorted_keys
    return found


def adjacent_ids(queries: list[bytes], word_ids: dict[bytes, int]
                 ) -> tuple[np.ndarray, bool]:
    """Return (ids, well_formed) for "first,second" query lines.

    ids is an (n, 2) array of word ids. An id is -1 for an unknown word, and
    both are -1 unless the line has exactly one comma. well_formed is True
    when every line is two [A-Za-z0-9]+ words separated by one comma; when
    False, some lines may still be well formed.
    """
    text = b"\n".join(queries).lower()
    text_bytes = np.frombuffer(text, dtype=np.uint8)
    is_separator = (text_bytes == 0x2C) | (text_bytes == 0x0A)
    separators = text_bytes[is_separator]
    if (len(separators) == 2 * len(queries) - 1
            and (separators[0::2] == 0x2C).all()):
        # Every line has exactly one comma, so one flat split lines up.
        words = text.replace(b"\n", b",").split(b",")
        ids = np.fromiter(map(word_ids.get, words, repeat(-1)),
                          dtype=np.int64, count=len(words)).reshape(-1, 2)
        # No word is empty when separators are never at either end of the
        # text or next to each other.
        positions = np.flatnonzero(is_separator)
        well_formed = bool(
            ADJACENT_BYTES[text_bytes].all()
            and positions[0] > 0 and positions[-1] < len(text) - 1
            and (np.diff(positions) > 1).all()
        )
        return ids, well_formed
    id_pairs = []
    for query_line in queries:
        parts = query_line.lower().split(b",")
        id_pairs.append((word_ids.get(parts[0], -1), word_ids.get(parts[1], -1))
                   if len(parts) == 2 else (-1, -1))
    return np.array(id_pairs, dtype=np.int64).reshape(-1, 2), False


def adjacent_chunk(lines: list[bytes], word_ids: dict[bytes, int],
                   bigrams: np.ndarray, forward: bool,
                   phrase_found: Callable[[bytes], bool],
                   invert: bool = False
                   ) -> tuple[list[bytes], bytes | None]:
    """Return (matching query lines, first malformed line or None).

    Matches are only those before the malformed line. With invert, the
    query lines returned are those that do not match. Lines with a part of
    more than one word are checked with phrase_found.
    """
    queries = [line.rstrip(b"\r\n") for line in lines]
    ids, well_formed = adjacent_ids(queries, word_ids)
    known = (ids >= 0).all(axis=1)
    end = len(queries)
    phrase_lines = []
    if not well_formed:
        # Known words are all [a-z0-9]+, so the regex check is only needed
        # for lines with an unknown part. A part with a space is never a
        # known word.
        for i in np.flatnonzero(~known):
            if ADJACENT_FILE_QUERY.fullmatch(queries[i]) is None:
                end = i
                break
            if b" " in queries[i]:
                phrase_lines.append(i)
    first = ids[:, 0].astype(np.uint64)
    second = ids[:, 1].astype(np.uint64)
    keys = first << np.uint64(32) | second
    if not forward:
        keys = np.concatenate((keys, second << np.uint64(32) | first))
    found = np.asarray(
        known & in_sorted(keys, bigrams).reshape(-1, len(queries)).any(axis=0))
    for i in phrase_lines:
        found[i] = phrase_found(queries[i])
    if invert:
        found = ~found
    matches = [queries[i] for i in np.flatnonzero(found[:end])]
    return matches, queries[end] if end < len(queries) else None


def print_adjacent_queries(source, word_ids: dict[bytes, int],
                           bigrams: np.ndarray, forward: bool,
                           phrase_found: Callable[[bytes], bool],
                           threads: int = 1, invert: bool = False) -> None:
    """Print -f -j query lines whose two words are adjacent in some clue.

    With invert, print the lines whose words are not adjacent in any clue.

    Lines are checked a chunk at a time against the sorted bigram keys.
    With threads > 1, chunks are checked on a thread pool and printed in
    input order.
    """
    chunks = iter(lambda: list(islice(source, ADJACENT_CHUNK)), [])
    if threads == 1:
        results = (adjacent_chunk(lines, word_ids, bigrams, forward,
                                  phrase_found, invert)
                   for lines in chunks)
    else:
        results = threaded_results(chunks, threads, adjacent_chunk,
                                   word_ids, bigrams, forward, phrase_found,
                                   invert)
    for matches, bad_line in results:
        if matches:
            print(b"\n".join(matches).decode("utf-8", errors="replace"))
        if bad_line is not None:
            raise ValueError(
                "two words required for --adjacent: "
                f"{bad_line.decode('utf-8', errors='replace')!r}"
            )


def threaded_results(chunks, threads: int, function, *args):
    """Yield function(chunk, *args) for each chunk, in order, on a thread pool.

    At most 2 * threads chunks are read ahead, so memory stays bounded.
    """
    with ThreadPoolExecutor(threads) as pool:
        pending: deque[Future] = deque()
        try:
            for chunk in chunks:
                pending.append(pool.submit(function, chunk, *args))
                if len(pending) >= 2 * threads:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def print_letter_pairs(data_path: Path, index_path: Path, letters: str,
                       dict_path: str, min_length: int) -> None:
    """Print "first,second" for each adjacent clue word pair that fits.

    A pair is printed once, as first,second with first before second in
    tokens.txt order, when the words differ, are both in dict_path and at
    least min_length long, and their letters together fit within letters.
    Output is sorted.
    """
    validate_index(data_path, index_path)
    if not letters.isascii() or not letters.isalpha():
        raise ValueError(f"letters must be a-z: {letters!r}")
    bag_bytes = letters.lower().encode("ascii")
    bag = np.bincount(np.frombuffer(bag_bytes, np.uint8) - 97, minlength=26)
    tokens = (index_path / "tokens.txt").read_bytes().splitlines()
    source = sys.stdin.buffer if dict_path == "-" else open(dict_path, "rb")
    try:
        allowed = set(source.read().splitlines())
    finally:
        if dict_path != "-":
            source.close()
    counts = np.zeros((len(tokens), 26), dtype=np.int64)
    fits = np.zeros(len(tokens), dtype=bool)
    for i, token in enumerate(tokens):
        if len(token) >= min_length and token.isalpha() and token in allowed:
            token_counts = np.bincount(np.frombuffer(token, np.uint8) - 97,
                                       minlength=26)
            if (token_counts <= bag).all():
                counts[i] = token_counts
                fits[i] = True
    bigrams = np.load(index_path / "bigrams.npy")
    first = (bigrams >> np.uint64(32)).astype(np.int64)
    second = (bigrams & np.uint64(U32_MAX)).astype(np.int64)
    keep = fits[first] & fits[second] & (first != second)
    first, second = first[keep], second[keep]
    keep = (counts[first] + counts[second] <= bag).all(axis=1)
    first, second = first[keep], second[keep]
    keys = np.unique(np.minimum(first, second) << 32
                     | np.maximum(first, second))
    sys.stdout.buffer.write(b"".join(
        tokens[key >> 32] + b"," + tokens[key & U32_MAX] + b"\n"
        for key in keys.tolist()
    ))


def clue_word_index(postings: np.ndarray, starts: list[int],
                    clue_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Invert postings into (clue_start, words): each clue's word ids."""
    word_ids = np.repeat(np.arange(len(starts) - 1, dtype=np.uint32),
                         np.diff(starts))
    words = word_ids[np.argsort(postings, kind="stable")]
    clue_start = np.zeros(clue_count + 1, dtype=np.int64)
    np.cumsum(np.bincount(postings, minlength=clue_count), out=clue_start[1:])
    return clue_start, words


def neighbors(word_id: int, starts: list[int], postings: np.ndarray,
              clue_start: np.ndarray, words: np.ndarray) -> bytes:
    """Return a per-word-id mask of words sharing at least one clue with word_id."""
    clues = postings[starts[word_id] : starts[word_id + 1]]
    begin = clue_start[clues]
    lengths = clue_start[clues + 1] - begin
    positions = (np.arange(lengths.sum())
                 + np.repeat(begin - (np.cumsum(lengths) - lengths), lengths))
    mask = np.zeros(len(starts) - 1, dtype=np.uint8)
    mask[words[positions]] = 1
    return mask.tobytes()


def _format_mtime_ns(mtime_ns: int) -> str:
    """Return mtime_ns as local time with nanoseconds, plus the raw value."""
    stamp = datetime.fromtimestamp(mtime_ns // 1_000_000_000).astimezone()
    return (f"{stamp:%Y-%m-%d %H:%M:%S}.{mtime_ns % 1_000_000_000:09d} "
            f"{stamp:%z} ({mtime_ns} ns)")


def _rebuild_hint(data_path: Path, index_path: Path) -> str:
    return (f"rebuild with: python cluer/build_index.py --data {data_path} "
            f"--index {index_path} --replace")


def validate_index(data_path: Path, index_path: Path) -> None:
    metadata_path = index_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    source_stat = data_path.stat()
    version = metadata.get("version")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported index version in {metadata_path}: index has "
            f"version {version!r}, this code reads version {FORMAT_VERSION}; "
            + _rebuild_hint(data_path, index_path))
    differences = []
    if metadata["source_size"] != source_stat.st_size:
        change = source_stat.st_size - metadata["source_size"]
        differences.append(
            f"  size:  index built from {metadata['source_size']} bytes, "
            f"cluedata is now {source_stat.st_size} bytes ({change:+d})")
    if metadata["source_mtime_ns"] != source_stat.st_mtime_ns:
        direction = ("newer" if source_stat.st_mtime_ns
                     > metadata["source_mtime_ns"] else "older")
        differences.append(
            "  mtime: index built from "
            f"{_format_mtime_ns(metadata['source_mtime_ns'])},\n"
            "         cluedata is now "
            f"{_format_mtime_ns(source_stat.st_mtime_ns)} ({direction})")
    if differences:
        raise ValueError(
            f"index does not match cluedata\n  index:    {index_path}\n"
            f"  cluedata: {data_path}\n" + "\n".join(differences) + "\n"
            + _rebuild_hint(data_path, index_path))


def query(data_path: Path, index_path: Path, input_path: str | None,
          query_text: str | None,
          json_output: bool = False, show_results: bool = False,
          adjacent: bool = False, exact: bool = False,
          forward: bool = False, sorted_input: bool = False,
          threads: int = 1, invert: bool = False) -> None:
    query_bytes = (query_text or "").encode("utf-8")
    if (adjacent and input_path is None
            and ADJACENT_QUERY.fullmatch(query_bytes) is None):
        raise ValueError(
            f"two words required for --adjacent: {query_text!r}"
        )
    if (exact and input_path is None
            and EXACT_QUERY.fullmatch(query_bytes) is None):
        raise ValueError("one or two words required for --exact")
    validate_index(data_path, index_path)
    tokens = (index_path / "tokens.txt").read_bytes().splitlines()
    word_ids = {word: i for i, word in enumerate(tokens)}
    answers = (index_path / "answers.txt").read_bytes().splitlines()
    # Python ints for scalar reads; plain ndarray views skip np.memmap's
    # per-index overhead while still reading the mapped pages.
    starts = np.load(index_path / "postings_start.npy").tolist()
    postings = np.asarray(np.load(index_path / "postings.npy", mmap_mode="r"))
    clue_off = np.asarray(np.load(index_path / "clue_off.npy", mmap_mode="r"))
    ref_start = np.asarray(np.load(index_path / "ref_start.npy", mmap_mode="r"))
    refs = np.asarray(np.load(index_path / "refs.npy", mmap_mode="r"))
    chunked = adjacent and input_path is not None and not show_results
    bigrams = (set(np.load(index_path / "bigrams.npy").tolist())
               if adjacent and not chunked else set())
    query_only = (input_path is not None and not show_results
                  and not (adjacent or exact or forward))
    clue_index = None
    lead_id = None
    lead_neighbors = b""

    source: BinaryIO | tuple[bytes]
    if input_path is None:
        source = (query_bytes,)
    else:
        source = sys.stdin.buffer if input_path == "-" else open(input_path, "rb")
    try:
        with data_path.open("rb") as stream, mmap.mmap(
            stream.fileno(), 0, access=mmap.ACCESS_READ
        ) as data:
            if chunked:
                sorted_bigrams = np.load(index_path / "bigrams.npy")

                def phrase_found(query_line: bytes) -> bool:
                    """Return whether a well-formed -f -j line matches."""
                    runs = adjacent_runs(query_line, b",", forward)
                    if not all(word in word_ids for word in runs[0]):
                        return False
                    runs = [run for run in runs if in_sorted(
                        np.array(run_bigram_keys(run, word_ids),
                                 dtype=np.uint64), sorted_bigrams).all()]
                    if not runs:
                        return False
                    for clue_id in clues_with_all(
                            [word_ids[word] for word in set(runs[0])],
                            starts, postings).tolist():
                        offset = int(clue_off[clue_id])
                        clue_words = clean_words(
                            data[offset + 1 : offset + 1 + data[offset]])
                        if any(contains_run(clue_words, run) for run in runs):
                            return True
                    return False

                print_adjacent_queries(source, word_ids, sorted_bigrams,
                                       forward, phrase_found, threads, invert)
                return
            # With invert, the previous line is printed when the next one
            # starts (or the input ends) unless a match cleared it.
            unmatched = None
            for line in source:
                if unmatched is not None:
                    print(unmatched.decode("utf-8", errors="replace"))
                raw_query = line.rstrip(b"\r\n")
                unmatched = raw_query if invert else None
                if adjacent:
                    # A command-line QUERY may use a comma instead of a space.
                    separator = (b" " if input_path is None
                                 and b"," not in raw_query else b",")
                    runs = adjacent_runs(raw_query, separator, forward)
                    # Known words are all [a-z0-9]+, so the regex check is
                    # only needed for lines with an unknown word.
                    if not (runs and all(word in word_ids
                                         for word in runs[0])):
                        pattern = (ADJACENT_QUERY if input_path is None
                                   else ADJACENT_FILE_QUERY)
                        if pattern.fullmatch(raw_query) is None:
                            raise ValueError(
                                "two words required for --adjacent: "
                                f"{raw_query.decode('utf-8', errors='replace')!r}"
                            )
                        continue
                    words = set(runs[0])
                    lead_word = runs[0][0]
                elif exact:
                    separator = b" " if input_path is None else b","
                    parts = raw_query.lower().split(separator)
                    # Known words are all [a-z0-9]+, so the regex check is
                    # only needed for lines with an unknown part.
                    if not (len(parts) in (1, 2)
                            and all(part in word_ids for part in parts)):
                        pattern = (EXACT_QUERY if input_path is None
                                   else EXACT_FILE_QUERY)
                        if pattern.fullmatch(raw_query) is None:
                            raise ValueError(
                                "one or two words required for --exact")
                        continue
                    words = set(parts)
                    lead_word = parts[0]
                    exact_words = [parts]
                    if len(parts) == 2 and not forward:
                        exact_words.append([parts[1], parts[0]])
                elif input_path is None:
                    ordered_words = [word for word in
                                     raw_query.lower().replace(b"'", b"").split(b" ")
                                     if word]
                    words = set(ordered_words)
                else:
                    # A plain split gives the same words as clean_words when
                    # every part is a known word; otherwise use the regex.
                    ordered_words = raw_query.lower().split(b",")
                    if not all(word in word_ids for word in ordered_words):
                        ordered_words = clean_words(raw_query)
                    words = set(ordered_words)
                    lead_word = ordered_words[0] if ordered_words else b""
                if not words or any(word not in word_ids for word in words):
                    continue
                if adjacent:
                    runs = [run for run in runs
                            if all(key in bigrams for key in
                                   run_bigram_keys(run, word_ids))]
                    if not runs:
                        continue
                elif sorted_input and len(words) == 2:
                    # Consecutive lines usually share a lead word, so its
                    # co-occurring words are computed once and reused.
                    if clue_index is None:
                        clue_index = clue_word_index(postings, starts,
                                                     len(clue_off))
                    if word_ids[lead_word] != lead_id:
                        lead_id = word_ids[lead_word]
                        lead_neighbors = neighbors(lead_id, starts, postings,
                                                   *clue_index)
                    other = next(word for word in words if word != lead_word)
                    if not lead_neighbors[word_ids[other]]:
                        continue
                    if query_only:
                        if invert:
                            unmatched = None
                        else:
                            print(raw_query.decode("utf-8", errors="replace"))
                        continue
                matches = clues_with_all([word_ids[word] for word in words],
                                         starts, postings)
                if not len(matches):
                    continue
                if query_only:
                    if invert:
                        unmatched = None
                    else:
                        print(raw_query.decode("utf-8", errors="replace"))
                    continue
                printed_query = False
                for clue_id in matches:
                    clue_id = int(clue_id)
                    offset = int(clue_off[clue_id])
                    clue = data[offset + 1 : offset + 1 + data[offset]]
                    if exact:
                        if clean_words(clue) not in exact_words:
                            continue
                    elif adjacent:
                        clue_words = clean_words(clue)
                        if not any(contains_run(clue_words, run)
                                   for run in runs):
                            continue
                    elif forward:
                        remaining = iter(clean_words(clue))
                        if not all(word in remaining for word in ordered_words):
                            continue
                    if invert:
                        unmatched = None
                        break
                    if input_path is not None and not printed_query:
                        print(raw_query.decode("utf-8", errors="replace"))
                        printed_query = True
                    if input_path is not None and not show_results:
                        break
                    decoded_refs: list[dict[str, Any]] = [
                        {"answer": answers[int(ref) >> 1].decode("latin-1"),
                         "bit": int(ref) & 1}
                        for ref in refs[ref_start[clue_id] : ref_start[clue_id + 1]]
                    ]
                    clue_text = clue.decode("latin-1")
                    if json_output:
                        print(json.dumps({
                            "query": raw_query.decode("utf-8", errors="replace"),
                            "offset": offset,
                            "clue": clue_text,
                            "answers": decoded_refs,
                        }, ensure_ascii=False))
                    else:
                        answer_text = ", ".join(ref["answer"] for ref in decoded_refs)
                        print(f"0x{offset:x} {clue_text!r} -> {answer_text}")
            if unmatched is not None:
                print(unmatched.decode("utf-8", errors="replace"))
    finally:
        if not isinstance(source, tuple) and source is not sys.stdin.buffer:
            source.close()


def query_answer(data_path: Path, index_path: Path, answer_text: str,
                 json_output: bool = False) -> None:
    validate_index(data_path, index_path)
    answers = (index_path / "answers.txt").read_bytes().splitlines()
    needle = answer_text.encode("utf-8").upper()
    answer_ids = [i for i, answer in enumerate(answers) if answer.upper() == needle]
    if not answer_ids:
        return

    clue_off = np.load(index_path / "clue_off.npy", mmap_mode="r")
    ref_start = np.load(index_path / "ref_start.npy", mmap_mode="r")
    refs = np.load(index_path / "refs.npy", mmap_mode="r")
    positions = np.flatnonzero(np.isin(refs >> 1, answer_ids))
    clue_ids = np.unique(np.searchsorted(ref_start, positions, side="right") - 1)
    answer_id_set = set(answer_ids)

    with data_path.open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        for clue_id in clue_ids:
            clue_id = int(clue_id)
            offset = int(clue_off[clue_id])
            clue = data[offset + 1 : offset + 1 + data[offset]].decode("latin-1")
            decoded_refs: list[dict[str, Any]] = [
                {"answer": answers[int(ref) >> 1].decode("latin-1"),
                 "bit": int(ref) & 1}
                for ref in refs[ref_start[clue_id] : ref_start[clue_id + 1]]
                if int(ref) >> 1 in answer_id_set
            ]
            if json_output:
                print(json.dumps({
                    "query": answer_text,
                    "offset": offset,
                    "clue": clue,
                    "answers": decoded_refs,
                }, ensure_ascii=False))
            else:
                answer_names = ", ".join(ref["answer"] for ref in decoded_refs)
                print(f"0x{offset:x} {clue!r} -> {answer_names}")
