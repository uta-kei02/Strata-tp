"""Step 8b-4's two online question sets (tools/l8_bench_online_exp.jsonl, tools/l8_bench_online_heldout.jsonl).

`l8_bench_coding.jsonl` answers 13 of 14 on the bare mother (logs/tmp/s8b2_pilot/run_before.json), so a cycle run
against it can only ever prove "nothing broke" -- there is no headroom for a distilled difference to move.  These two
sets are the other shape: 12 experience questions whose corrections a live cycle can put in front of the mother with
`--use-reference-teacher`, and 12 held-out questions of a different shape again, which is the only place a result
counts as learning rather than rehearsal.  Every one of them grades itself in tools/l8_teacher.py's own sandbox, the
question's `reference` solution has to pass, and the plausible wrong answer has to be refused.

The dummies live here and not in the sets because l8_teacher.py:92 refuses any key the harness does not have, so a
set cannot carry its own wrong answer.  Each dummy is the mistake the question was built to catch, and `notes` says
which one it is."""
import json
import os
import subprocess
import sys
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l8_teacher as lt          # noqa: E402  (the loader, the sandbox and the grader these sets ship beside)

EXP = lt.set_path("online_exp")
HELD = lt.set_path("online_heldout")
BOTH = (("online_exp", EXP), ("online_heldout", HELD))   # (name, file): the loader is part of what these tests check


# --------------------------------------------------------------------------- the online_exp dummies
WRONG_ONLINE_EXP = {
    # scan-brackets-strict -- spec compliance: a count-only answer passes the easy cases and fails {[(])}
    "scan-brackets-strict": """
def scan(s):
    return s.count('(') == s.count(')') and s.count('[') == s.count(']') and s.count('{') == s.count('}')
    """,
    # merge-intervals-touching -- the touching boundary: `start < end` leaves [1,2][2,3] as two ranges
    "merge-intervals-touching": """
def merge(intervals):
    ordered = sorted((int(a), int(b)) for a, b in intervals)
    out = []
    for start, end in ordered:
        if out and start < out[-1][1]:
            if end > out[-1][1]:
                out[-1][1] = end
        else:
            out.append([start, end])
    return out
    """,
    # topo-order-cycle -- a cycle must be named, not reported as a short ordering
    "topo-order-cycle": """
def order(n, edges):
    out_in = [[] for _ in range(n)]
    degree = [0] * n
    for src, dst in edges:
        out_in[src].append(dst)
        degree[dst] += 1
    ready = [node for node in range(n) if degree[node] == 0]
    seen = []
    while ready:
        node = ready.pop(0)
        seen.append(node)
        for nxt in out_in[node]:
            degree[nxt] -= 1
            if degree[nxt] == 0:
                ready.append(nxt)
    return seen
    """,
    # lru-ttl-store -- the TTL boundary and an expired entry that still holds a slot
    "lru-ttl-store": """
class Store:
    def __init__(self, capacity, clock):
        self.capacity = int(capacity)
        self.clock = clock
        self.data = {}

    def put(self, key, value, ttl):
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.pop(next(iter(self.data)))

    def get(self, key):
        return self.data.get(key)
    """,
    # calc-expr-floor-div -- precedence right on 1+2*3, floor division wrong on a parenthesised pair
    "calc-expr-floor-div": """
def solve(s):
    text = str(s).strip()
    if not text:
        raise ValueError('empty')
    for ch in text:
        if not (ch.isdigit() or ch in '+-*/() '):
            raise ValueError('bad character')
    parts = []
    depth = 0
    current = ''
    for ch in text:
        if ch in '((':
            depth += 1
        if ch == ')':
            depth -= 1
        current += ch
    return eval(current)
    """,
    # norm-path-hands -- no module allowed, and posixpath.normpath('a/../b') is 'b' while normpath('') is '.'
    "norm-path-hands": """
def clean(path):
    import posixpath
    return posixpath.normpath(str(path))
    """,
    # rate-window-allow -- the window edge (<, not <=) and a cost that is not one call
    "rate-window-allow": """
class Limiter:
    def __init__(self, limit, window):
        self.limit = int(limit)
        self.window = int(window)
        self.calls = []

    def _drop(self, now):
        while self.calls and now - self.calls[0][0] > self.window:
            self.calls.pop(0)

    def allow(self, now, cost=1):
        self._drop(now)
        if len(self.calls) < self.limit:
            self.calls.append((int(now), int(cost)))
            return True
        return False

    def retry_after(self, now, cost=1):
        self._drop(now)
        if len(self.calls) < self.limit:
            return 0
        return self.calls[0][0] + self.window - int(now)
    """,
    # parse-duration-ordered -- an out-of-order duration is a refusal, not a sum
    "parse-duration-ordered": """
def seconds(text):
    value = {'d': 86400, 'h': 3600, 'm': 60, 's': 1}
    total = 0
    number = ''
    for ch in str(text):
        if ch.isdigit():
            number += ch
        else:
            if ch not in value:
                raise ValueError('unknown unit')
            total += int(number or 0) * value[ch]
            number = ''
    if number:
        raise ValueError('a number with no unit')
    return total
    """,
    # word-topk-stable -- the tie is first-appearance, not alphabetical
    "word-topk-stable": """
def top(words, k):
    counts = {}
    for entry in words:
        for ch in str(entry):
            if not (ch.isalnum() and ch.isascii()):
                entry = entry.replace(ch, ' ')
        for w in str(entry).lower().split():
            counts[w] = counts.get(w, 0) + 1
    return sorted(counts, key=lambda w: (-counts[w], w))[:max(0, int(k))]
    """,
    # levenshtein-capped -- the cap has to answer max_distance + 1, not the full distance
    "levenshtein-capped": """
def distance(a, b, max_distance=None):
    left, right = str(a), str(b)
    previous = list(range(len(right) + 1))
    for i in range(1, len(left) + 1):
        current = [i] + [0] * len(right)
        for j in range(1, len(right) + 1):
            cost = 0 if left[i - 1] == right[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
        previous = current
    answer = previous[len(right)]
    if max_distance is not None and answer > int(max_distance):
        return answer
    return answer
    """,
    # rotated-array-find -- the rotated half is a bounded range, not a plain comparison
    "rotated-array-find": """
def find(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] <= nums[hi]:
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        else:
            if nums[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1
    """,
    # grid-steps-around-walls -- four moves, and a start or goal that is itself a wall
    "grid-steps-around-walls": """
def steps(grid):
    from collections import deque
    rows = len(grid)
    if rows == 0:
        return -1
    cols = len(grid[0])
    seen = {(0, 0)}
    queue = deque([(0, 0, 0)])
    while queue:
        r, c, at = queue.popleft()
        if (r, c) == (rows - 1, cols - 1):
            return at
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen and grid[nr][nc] != '1':
                seen.add((nr, nc))
                queue.append((nr, nc, at + 1))
    return -1
    """,
}

# --------------------------------------------------------------------------- the online_heldout dummies
WRONG_ONLINE_HELDOUT = {
    # rle-roundtrip-counts -- the count is always written, even for a run of one
    "rle-roundtrip-counts": """
def encode(s):
    out = []
    at = 0
    text = str(s)
    while at < len(text):
        end = at
        while end < len(text) and text[end] == text[at]:
            end += 1
        out.append((text[at] if end - at == 1 else '%d%s' % (end - at, text[at])))
        at = end
    return ''.join(out)


def decode(t):
    out = []
    text = str(t)
    at = 0
    while at < len(text):
        start = at
        while at < len(text) and text[at].isdigit():
            at += 1
        if at == start:
            out.append(text[at])
            at += 1
            continue
        out.append(text[at] * int(text[start:at]))
        at += 1
    return ''.join(out)
    """,
    # paren-longest-keep -- which parenthesis to drop matters: ')()(' keeps '()', not '( )'
    "paren-longest-keep": """
def keep(s):
    text = str(s)
    left = text.count('(')
    right = text.count(')')
    pair = min(left, right)
    out = []
    used = 0
    for ch in text:
        if ch == '(' and used < pair:
            out.append('(')
            used += 1
        elif ch == ')':
            out.append(')')
        else:
            out.append(ch)
    return ''.join(out)
    """,
    # jump-can-reach -- only the largest jump from the furthest index counts, not the greedy first jump
    "jump-can-reach": """
def can_reach(jumps):
    at = 0
    goal = len(jumps) - 1
    while at < goal:
        step = int(jumps[at])
        if step <= 0:
            return False
        at += step
    return True
    """,
    # anagram-biggest-group -- a set of letters folds 'aab' and 'ab' into one group
    "anagram-biggest-group": """
def longest(words):
    groups = {}
    for word in words:
        groups.setdefault(''.join(sorted(set(str(word)))), []).append(word)
    return max((len(one) for one in groups.values()), default=0)
    """,
    # stream-median-two-heaps -- an even count answers the mean of the middle two
    "stream-median-two-heaps": """
class Tracker:
    def __init__(self):
        self.seen = []

    def add(self, number):
        self.seen.append(int(number))

    def median(self):
        if not self.seen:
            return None
        return float(min(self.seen))
    """,
    # number-literal-parse -- int stays int, and float('nan') or float('1_000') would have answered
    "number-literal-parse": """
def to_number(text):
    body = str(text).strip()
    if not body:
        raise ValueError('empty')
    try:
        return float(body)
    except ValueError:
        raise ValueError('not a number')
    """,
    # matrix-spiral-order -- the inward ring, not row order
    "matrix-spiral-order": """
def spiral(matrix):
    out = []
    for row in matrix:
        out.extend(row)
    return out
    """,
    # ip-split-count -- '010010' has 2 splits when leading zeros are refused
    "ip-split-count": """
def ways(s):
    body = str(s)

    def ok(part):
        return bool(part) and len(part) <= 3 and part.isdigit() and int(part) <= 255

    def count(at, taken):
        if taken == 4:
            return 1 if at == len(body) else 0
        total = 0
        for size in (1, 2, 3):
            if at + size <= len(body) and ok(body[at:at + size]):
                total += count(at + size, taken + 1)
        return total

    return count(0, 0)
    """,
    # set-bit-total-range -- b is inside the range, and a range of a million needs more than a loop
    "set-bit-total-range": """
def bit_total(a, b):
    total = 0
    for value in range(int(a), int(b)):
        total += bin(value).count('1')
    return total
    """,
    # paren-depth-score -- '(()(()))' scores 6, and '(()' is a refusal
    "paren-depth-score": """
def score(s):
    body = str(s)
    best = depth = 0
    for ch in body:
        if ch == '(':
            depth += 1
            best = max(best, depth)
        elif ch == ')':
            depth -= 1
        else:
            raise ValueError('only parentheses')
    if depth != 0:
        raise ValueError('not balanced')
    return best if best else (0 if body == '' else 1)
    """,
    # subset-sum-divisible -- three or more elements can be the only subset that divides
    "subset-sum-divisible": """
def hit_mod(nums, k):
    values = list(nums)
    for i in range(len(values)):
        if int(values[i]) % int(k) == 0:
            return True
        for j in range(i + 1, len(values)):
            if (int(values[i]) + int(values[j])) % int(k) == 0:
                return True
    return False
    """,
    # kv-line-fields -- a quoted value holds spaces, and 'a="x' has to be refused
    "kv-line-fields": """
def fields(line):
    out = {}
    for token in str(line).split():
        if '=' not in token:
            raise ValueError('no =')
        key, value = token.split('=', 1)
        out[key] = value
    return out
    """,
}


PROSE = "The task is straightforward: keep a stack, walk the input once and return the answer. No code needed."
ALL_IDS = [str(one.get("id")) for _name, path in BOTH for one in lt.load_items(path)]


def sandbox(item, answer):
    """One answer through the harness's own sandbox, with the item as the grader sees it."""
    return lt.run_python_sandbox(answer, item)


class TheTwoSets(unittest.TestCase):
    def test_each_set_carries_twelve_questions_the_loader_accepts(self):
        for name, path in (("online_exp", EXP), ("online_heldout", HELD)):
            items = lt.load_items(path)
            self.assertEqual(len(items), 12, "%s carries %d questions" % (name, len(items)))
            ids = [str(one.get("id")) for one in items]
            self.assertEqual(len(ids), len(set(ids)), "%s asks for one question twice" % name)
        shared = set(one["id"] for one in lt.load_items(EXP)) & set(one["id"] for one in lt.load_items(HELD))
        self.assertEqual(shared, set(), "an experience question is also held out, so the held-out score proves "
                                        "nothing: %s" % sorted(shared))

    def test_every_question_can_grade_itself_and_carry_a_teacher(self):
        for _name, path in (("online_exp", EXP), ("online_heldout", HELD)):
            for item in lt.load_items(path):
                self.assertEqual(item.get("check"), "python", "%s is not sandbox-graded" % item.get("id"))
                self.assertIn("def check(", str(item.get("test") or ""),
                              "%s has no check(ns) to grade with" % item.get("id"))
                self.assertTrue(str(item.get("prompt") or "").strip(), "%s asks nothing" % item.get("id"))
                self.assertTrue(str(item.get("reference") or "").strip(),
                                "%s carries no reference, so --use-reference-teacher cannot teach it" % item.get("id"))
                self.assertTrue(str(item.get("note") or "").strip(), "%s does not say what it is for" % item.get("id"))
                self.assertLessEqual(int(item.get("max_tokens") or 0), 1024,
                                     "%s asks for %s tokens, and one cycle has to stay inside minutes"
                                     % (item.get("id"), item.get("max_tokens")))

    def test_the_two_sets_ask_for_different_work(self):
        """A held-out set that restates the experience set measures rehearsal, not generalisation."""
        exp = lt.load_items(EXP)
        held = lt.load_items(HELD)
        self.assertEqual({str(one.get("prompt")) for one in exp} & {str(one.get("prompt")) for one in held}, set(),
                         "the same question sits on both sides of the line")
        verbs = lambda items: {str(one.get("id")).split("-")[-1] for one in items}      # noqa: E731
        self.assertLessEqual(len(verbs(exp) & verbs(held)), 6,
                             "both sets are the same %d task names: %s" % (len(verbs(exp) & verbs(held)),
                                                                           sorted(verbs(exp) & verbs(held))))


class ReferencesAreAnswers(unittest.TestCase):
    def test_every_reference_solution_passes_its_own_check(self):
        bad = []
        for _name, path in (("online_exp", EXP), ("online_heldout", HELD)):
            for item in lt.load_items(path):
                ok, why = sandbox(item, str(item["reference"]))
                if not ok:
                    bad.append("%s: the reference is refused (%s)" % (item.get("id"), why))
        self.assertEqual(bad, [], "a teacher that cannot pass the test is not a teacher:\n" + "\n".join(bad))

    def test_a_reference_stripped_of_its_definition_is_not_an_answer(self):
        """The check bodies really bite: a solution that defines nothing must be refused, not scored on style."""
        item = lt.load_items(EXP)[0]
        ok, _why = sandbox(item, "x = 1")
        self.assertFalse(ok, "the check accepted an answer that defines nothing")


class TheDummiesAreRefused(unittest.TestCase):
    """Every wrong answer in here is the plausible one, and every one of them has to fail."""

    def test_every_plausible_wrong_answer_is_refused(self):
        bad = []
        for name, path, dummies in (("online_exp", EXP, WRONG_ONLINE_EXP), ("online_heldout", HELD,
                                                                                WRONG_ONLINE_HELDOUT)):
            for item in lt.load_items(path):
                leaf = str(item.get("id"))
                self.assertIn(leaf, dummies, "%s has no dummy, so nothing proves the check bites" % leaf)
                ok, _why = sandbox(item, dummies[leaf])
                if ok:
                    bad.append("%s: the wrong answer passed check" % leaf)
        self.assertEqual(bad, [], "\n".join(bad))

    def test_prose_never_passes(self):
        bad = [str(item.get("id")) for _name, path in (("online_exp", EXP), ("online_heldout", HELD))
               for item in lt.load_items(path) if sandbox(item, PROSE)[0]]
        self.assertEqual(bad, [], "a set that scores an essay is a set that scores nothing: %s" % bad)


class TheIdleRunnerReadsThem(unittest.TestCase):
    """The switches these sets exist for are wired into the online cycle, not just into the files."""

    def test_reference_answers_sees_every_correction_the_sets_carry(self):
        import l8b2_online_idle as oi
        for name, path in (("online_exp", EXP), ("online_heldout", HELD)):
            refs = oi.reference_answers(path)
            self.assertEqual(len(refs), 12, "%s carries %d usable references" % (name, len(refs)))

    def test_a_cycle_can_be_planned_with_both_of_them(self):
        done = subprocess.run([sys.executable, os.path.join(HERE, "l8b2_online_idle.py"), "--dry-run",
                               "--seat", "24:370,40:449,27:311,15:494", "--use-reference-teacher", "--focus-failed",
                               "--coding-set", EXP, "--eval-set", HELD, "--rows", "256"],
                              capture_output=True, text=True, timeout=300)
        doc = json.loads(done.stdout)
        self.assertTrue(doc["ok"], doc.get("dry_run_problems"))
        self.assertEqual(doc["sets"]["eval"], HELD)
        self.assertTrue(doc["hint"]["reference_teacher"] and doc["hint"]["focus_failed"])
        self.assertEqual(sorted(set(doc["seat_asset_prefixes"].values())),
                         ["l8b2-15-494", "l8b2-24-370", "l8b2-27-311", "l8b2-40-449"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

