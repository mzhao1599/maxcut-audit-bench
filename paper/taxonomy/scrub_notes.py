#!/usr/bin/env python3
"""Nov 24: replace exact degree numbers in rater notes with letters, so notes don't publish solvers' triggers.

Within one note each distinct number gets one letter (x, y, z, w, v, u), so "degree-<a> node with
degree-<b> neighbours" -> "degree-x node with degree-y neighbours", "the <a>-<b>-<c> chain" -> "the x-y-z chain", and a
count before a degree ("three degree-<b> nodes") -> "several degree-y nodes" (<a>, <b>, <c> stand for numbers).
Only the note column changes; case, primary and secondary codes are copied unchanged.
    python3 paper/taxonomy/scrub_notes.py paper/taxonomy/rater_*.csv
"""
import csv, io, re, sys

LETTERS = "xyzwvutsrqp"
NUM = r"\d+"
DEG = re.compile(r"(?i)\b(deg(?:ree)?s?)(\s*(?:[-=<>]=?|==|≥|≤|of|is|to|exactly|at least|at most)?\s*)(\d+)(?![.\d])((?:\s*(?:/|,|and|or|-)\s*(?:deg(?:ree)?-?)?\d+(?![.\d]))*)")
CHAIN = re.compile(r"\b\d+(?:-\d+){2,}\b")
COUNT = re.compile(r"(?i)\b(two|three|four|five|six|seven|eight|[2-9])(\s+deg(?:ree)?-[a-z]\b)")
REGULAR = re.compile(r"(?i)\b(\d+)(-?regular)")


def scrub(note):
    names = {}
    letter = lambda m: names.setdefault(m, LETTERS[len(names) % len(LETTERS)])
    note = CHAIN.sub(lambda m: "-".join(letter(n) for n in m.group(0).split("-")), note)
    note = DEG.sub(lambda m: m.group(1) + m.group(2) + letter(m.group(3))
                   + re.sub(NUM, lambda n: letter(n.group(0)), m.group(4)), note)
    note = REGULAR.sub(lambda m: letter(m.group(1)) + m.group(2), note)
    note = COUNT.sub(lambda m: "several" + m.group(2), note)  # how many nodes a level has is part of the trigger too
    return note[:1].upper() + note[1:] if note.startswith("several") else note


for path in sys.argv[1:]:
    raw = open(path, newline="").read()
    rows = list(csv.reader(io.StringIO(raw)))
    head, body = rows[0], rows[1:]
    i = head.index("note")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\r\n" if "\r\n" in raw else "\n")
    w.writerow(head)
    for r in body:
        r = list(r)
        if len(r) > i:
            r[i] = scrub(r[i])
        w.writerow(r)
    open(path, "w", newline="").write(out.getvalue())
