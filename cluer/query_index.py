#!/usr/bin/env python3
"""Query the whole-word cluedata clue index.

    python cluer/query_index.py "new york"
    python cluer/query_index.py -j "new york"
    python cluer/query_index.py -j "new york,city"
    python cluer/query_index.py -f terms.txt
    python cluer/query_index.py -f terms.txt --forward
    python cluer/query_index.py -f terms.txt -r
    python cluer/query_index.py -f terms.txt -v
    python cluer/query_index.py -f - < terms.txt
    sort pairs.txt | python cluer/query_index.py -f - --sorted-input
    python cluer/query_index.py -e "new york"
    python cluer/query_index.py -a PEAR
    python cluer/query_index.py --letters LETTERS --dict words.txt

Space-separated QUERY words, or comma-separated words on each line of FILE,
can occur anywhere in a clue, in any order. -f prints each input query that
matches at least one clue; -r also prints its matching clues after the query.
-v instead prints each input query that matches no clue, including queries
with a word that is not in the index; it cannot be used with -r.
With -j, QUERY and each FILE line are two parts separated by a comma, and
each part is one or more alphanumeric words separated by single spaces. QUERY
may instead be two words separated by one space. Only clues where the two
parts are adjacent, in either order, match: "new york,city" matches
"New York City" and "City New York" but not "New city York". As in
nutrimatic's make-index, apostrophes are deleted and any other run of
characters that are not letters or digits separates words, so dont,stop
matches "Don't stop", teal,lamp matches '"Blue Teal" lamp', and wood,wood
does not match "Firewood wood".
With -e, QUERY takes one or two words separated by one space, and FILE lines
one or two words separated by a comma.
The clue's words, split as with -j, must be the word, or the two words in
either order, and nothing else. So -e "new york" matches "New York",
"York-New" and "New York!" but not "A New York", and -e "dont go" matches
"Don't go".
-e and -j cannot be combined.
--forward requires words in input order. Without -j or -e, other clue words
may appear between them. With -j or -e, only the input phrase order matches.
QUERY and -a print matches as "offset clue -> answers", as in find.py. --json
changes result lines to JSON, including the query and answer reference low
bits. Queries with no matches emit nothing. -a finds an exact answer and
prints its linked clues.
--letters prints, sorted, each first,second pair of different words that are
adjacent in some clue, are both in --dict FILE (- for stdin) and at least -m N
letters long (default 3), and fit together within LETTERS. It prints the
lines that -f - -j prints for the output of nutrimatic's pairs LETTERS -m N
given the index tokens in FILE, in a different order, without enumerating
every pair that fits.
--threads N checks -f -j input chunks on N threads (0 = one per CPU).
Output order is the same as with one thread. Other modes run on one thread.
--sorted-input speeds up -f when lines sharing a first word are consecutive
(for example, sorted input). Output is the same either way; unsorted input is
only slower.
"""

import argparse
import os
from pathlib import Path

from index import (DEFAULT_DATA, DEFAULT_INDEX, print_letter_pairs,
                   query, query_answer)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query", nargs="?", metavar="QUERY",
                        help="space-separated clue words to find (all required)")
    parser.add_argument("-f", "--file", metavar="FILE",
                        help="one comma-separated query per line, or - for stdin")
    parser.add_argument("-r", "--results", action="store_true",
                        help="with -f, print matching clues after each query")
    parser.add_argument("-v", "--invert-match", action="store_true",
                        help="with -f, print queries that match no clue")
    parser.add_argument("-j", "--adjacent", action="store_true",
                        help="require two parts adjacent in either order")
    parser.add_argument("-e", "--exact", action="store_true",
                        help="match the entire clue to one or two words")
    parser.add_argument("--forward", action="store_true",
                        help="require clue words in input order")
    parser.add_argument("--sorted-input", action="store_true",
                        help="with -f, input lines are grouped by first word")
    parser.add_argument("--threads", type=int, default=1, metavar="N",
                        help="with -f -j, threads to use (0 = one per CPU)")
    parser.add_argument("-a", "--answer", metavar="ANSWER",
                        help="find clues linked to this exact answer")
    parser.add_argument("--letters", metavar="LETTERS",
                        help="print adjacent word pairs that fit in LETTERS")
    parser.add_argument("--dict", metavar="FILE",
                        help="with --letters, allowed words, or - for stdin")
    parser.add_argument("-m", "--min-length", type=int, metavar="N",
                        help="with --letters, minimum word length (default 3)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="cluedata file (default: cluer/data/cluedata)")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX,
                        help="index directory (default: cluer/data/index)")
    parser.add_argument("--json", action="store_true",
                        help="format displayed clue results as JSON")
    args = parser.parse_args()
    if sum(value is not None for value in
           (args.query, args.file, args.answer, args.letters)) != 1:
        parser.error("provide exactly one of QUERY, -f/--file, -a/--answer, "
                     "or --letters")
    if (args.letters is None) != (args.dict is None):
        parser.error("--letters and --dict go together")
    if args.letters is not None:
        ignored = [flag for flag, used in (
            ("-j/--adjacent", args.adjacent), ("-e/--exact", args.exact),
            ("--forward", args.forward), ("--json", args.json)) if used]
        if ignored:
            parser.error(f"--letters cannot be used with {', '.join(ignored)}")
    elif args.min_length is not None:
        parser.error("-m/--min-length requires --letters")
    if args.results and args.file is None:
        parser.error("--results requires -f/--file")
    if args.invert_match and args.file is None:
        parser.error("-v/--invert-match requires -f/--file")
    if args.invert_match and args.results:
        parser.error("-v/--invert-match cannot be used with -r/--results")
    if args.sorted_input and args.file is None:
        parser.error("--sorted-input requires -f/--file")
    if args.exact and args.adjacent:
        parser.error("--exact cannot be used with -j/--adjacent")
    if args.adjacent and args.answer is not None:
        parser.error("two words required for --adjacent")
    if args.exact and args.answer is not None:
        parser.error("--exact cannot be used with -a/--answer")
    if args.forward and args.answer is not None:
        parser.error("--forward cannot be used with -a/--answer")
    if args.threads < 0:
        parser.error("--threads must be 0 or more")
    if args.threads != 1 and (args.file is None or not args.adjacent
                              or args.results):
        parser.error("--threads requires -f/--file and -j/--adjacent "
                     "without -r/--results")
    threads = args.threads or os.cpu_count() or 1
    try:
        if args.letters is not None:
            print_letter_pairs(args.data, args.index, args.letters,
                               args.dict,
                               3 if args.min_length is None
                               else args.min_length)
        elif args.answer is not None:
            query_answer(args.data, args.index, args.answer,
                         json_output=args.json)
        else:
            query(args.data, args.index, args.file, args.query,
                  json_output=args.json, show_results=args.results,
                  adjacent=args.adjacent, exact=args.exact,
                  forward=args.forward, sorted_input=args.sorted_input,
                  threads=threads, invert=args.invert_match)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
