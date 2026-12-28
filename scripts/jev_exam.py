"""Let a language model sit Jev's exam, and mark what it answered.

One call holds one question: the paper that `papers` prints, and nothing else. The question's id never goes with
it, because the id names the reaction, and knowing only the reaction already gets 25 of Jev A's 27 right.

    python scripts/jev_exam.py papers jev_a                        # print what an examinee sees
    python scripts/jev_exam.py ask jev_a replies.jsonl             # say what would go to Kimi K3, send nothing
    python scripts/jev_exam.py ask jev_a replies.jsonl --send      # send it; run again for what is still missing
    python scripts/jev_exam.py mark jev_a replies.jsonl [more...]  # marks, beside the ways of not thinking

`jev_b` works the same way. In its marks, "DFT runs" is how many structures go through DFT before the best one of
every reaction is found, if the examinee's yes puts a structure ahead of the others.

`ask` needs the `openai` package and a Moonshot key in MOONSHOT_API_KEY. Next to the replies it keeps a `.raw.jsonl`
with everything that came back, thinking included. The papers quote vendor reactions: ask their owner before
sending them anywhere.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

QUESTION = """\
QUESTION
{instructions}

true:  {true}
false: {false}

THE STRUCTURE
{state}

WHAT THE FIELDS MEAN
reaction: reactants >> products, as SMILES. Only the four atoms whose bonds change carry a number.
products_minus_reactants_eV: energy of the products minus energy of the reactants, from DFT, each molecule on its own.
bonds_that_must_change: the two bonds that must break and the two that must form. normal_length_A is the length in
  the relaxed molecules, length_now_A the distance in this structure, times_normal the second divided by the first.
ring_of_the_four_atoms: the numbered atoms close a four-membered ring at the transition state. Its four angles, and
  how far the atoms lie from their common plane at most.
bonds_that_must_not_change: all other bonds. How many there are, how many are broken (longer than 1.45 times normal),
  and the most stretched and the most squeezed of them.
unbonded_atoms_touching: pairs of atoms with no bond between them that are closer than 1.30 times the sum of their
  covalent radii. Pairs that are just as close in the relaxed molecules, and pairs within the ring, are not counted.
"""

ANSWER = """
ANSWER
Reply with one JSON object and nothing else:
"""

#: Everything an examinee is told. Changing one word starts a new exam: no marks before it can be compared.
PAPERS = {"jev_a": """\
You are the decision step in a pipeline that finds transition states of chemical reactions. A generative model
proposed a three-dimensional structure as the transition state of the reaction below. You are given a short
description of that structure, measured from its coordinates. Nothing has been calculated on it yet.

Refining means searching from this structure for a nearby saddle point, first on a learned potential-energy
surface and then with DFT, relaxing down both sides of it to see which molecules it connects, and counting its
imaginary frequencies with DFT.

""" + QUESTION + ANSWER + """\
{{"{name}": true or false, "probability": whole number from 0 to 100, how likely it is that true is the \
correct answer, "reason": "one or two sentences"}}
""", "jev_b": """\
You are the decision step in a pipeline that finds transition states of chemical reactions. The structure below was
proposed as the transition state of the reaction and then refined on a learned potential-energy surface. It is now
waiting in line for DFT. You are given a short description of it, measured from its coordinates, and what the learned
surface says about it. DFT has not calculated anything on it yet.

DFT certification means refining the structure with DFT and counting its imaginary frequencies. Where the learned
surface could tell which molecules its two sides lead to, that finding is kept. Where it could not, both sides are
relaxed down with DFT to find out.

""" + QUESTION + """\
on_the_learned_surface: what the learned surface says about the structure, which is a stationary point of it.
  barrier_eV: energy of the structure minus energy of the reactants, held together as a complex.
  place_in_line: its place among the structures of this reaction that are waiting for DFT, lowest barrier first.
  downward_curvature_Ha_per_A2: how strongly the surface curves down along its most downward direction, in hartree
    per square angstrom.
  two_sides_lead_to: the molecules the structure relaxes to when it is pushed off both ways along that direction. Not
    tried where the curvature is below 0.05, because the learned surface is not accurate enough to tell there.
""" + ANSWER + """\
{{"{name}": true or false, "probability": whole number from 0 to 100, "reason": "one or two sentences"}}
The probability says how likely it is that true is the correct answer: 0 means certainly false, 100 means certainly
true. An answer of false therefore comes with a number below 50.
"""}

#: Answers on file that are not settled (2026-12-28), so every mark is also given without them: DFT has not had the
#: last word, or the two sides were judged by the learned surface alone. data/jev_b/README.md gives the reasons.
UNSETTLED = {
    "jev_a": ("rxn3_ring6_elim_33/s1", "rxn3_ring6_elim_33/s2",
              "rxn4_ring6_open_33/s1", "rxn4_ring6_open_33/s2", "rxn4_ring6_open_33/s3", "rxn4_ring6_open_33/s4"),
    "jev_b": ("rxn2_ring4_open_27/s0", "rxn2_ring4_open_27/s1", "rxn2_ring4_open_27/s3", "rxn2_ring4_open_27/s4",
              "rxn3_ring6_elim_33/s1", "rxn3_ring6_elim_33/s2",
              "rxn4_ring6_open_33/s1", "rxn4_ring6_open_33/s2", "rxn4_ring6_open_33/s3", "rxn4_ring6_open_33/s4",
              "rxn4_ring6_open_33/s5", "rxn7_dehydro_54/s4"),
}


def questions(exam: str) -> list[dict]:
    """The questions that have an answer, in the order on file."""
    known = answers(exam)
    with open(DATA / exam / "questions.jsonl", encoding="utf-8") as f:
        return [q for q in map(json.loads, f) if q["id"] in known]


def answers(exam: str) -> dict[str, bool]:
    with open(DATA / exam / "answers.csv", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row["answer"] == "1" for row in csv.DictReader(f) if row["answer"]}


def paper(exam: str, q: dict) -> str:
    """One question as an examinee sees it."""
    (name, ask), = q["questions"].items()
    text = PAPERS[exam].format(name=name, instructions=ask["instructions"], true=ask["criteria"]["true"],
                               false=ask["criteria"]["false"],
                               state=json.dumps(q["state"], indent=1, ensure_ascii=False))
    reaction, guess = q["id"].split("/")
    if reaction in text or reaction.split("_")[0] in text or f"/{guess}" in text:
        raise ValueError(f"the paper of {q['id']} names its own question")
    return text


def read_reply(name: str, text: str) -> dict:
    """The JSON object in a reply, refused unless it answers in the form the paper asks for."""
    reply = json.loads(text[text.index("{"):text.rindex("}") + 1])
    if type(reply[name]) is not bool or type(reply["probability"]) is not int or not 0 <= reply["probability"] <= 100:
        raise ValueError(f"not in the form asked for: {text!r}")
    return {name: reply[name], "probability": reply["probability"], "reason": str(reply["reason"])}


def chance(name: str, reply: dict) -> int:
    """How likely true is, by this reply. A number on the other side of 50 than the answer can only be how sure the
    examinee was of that answer (Kimi K3 did this in Jev A), so it is turned around."""
    p = reply["probability"]
    return p if p == 50 or reply[name] == (p > 50) else 100 - p


def ask_kimi(client, model: str, effort: str, text: str) -> dict:
    """One call, streamed because thinking can take minutes: all that came back, and what it cost."""
    began, answer, thinking, last = time.time(), [], [], {}
    stream = client.chat.completions.create(
        model=model, reasoning_effort=effort, messages=[{"role": "user", "content": text}],
        stream=True, stream_options={"include_usage": True})
    for chunk in stream:
        last["model"] = chunk.model or last.get("model")
        if chunk.usage:
            last["usage"] = chunk.usage.model_dump(exclude_none=True)
        for choice in chunk.choices:
            if getattr(choice, "usage", None):              # Moonshot also reports it here
                last["usage"] = dict(choice.usage)
            answer.append(choice.delta.content or "")
            thinking.append(getattr(choice.delta, "reasoning_content", None) or "")
            last["finish_reason"] = choice.finish_reason or last.get("finish_reason")
    return {**last, "seconds": round(time.time() - began), "text": "".join(answer), "thinking": "".join(thinking)}


def replies(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def ask(args) -> int:
    asked = [q for q in questions(args.exam) if not args.only or q["id"].split("/")[0].split("_")[0] in args.only]
    done = {(r["id"], r["repeat"]) for r in replies(args.replies)}
    todo = [(k, q) for k in range(args.first, args.first + args.repeats) for q in asked if (q["id"], k) not in done]
    size = sum(len(paper(args.exam, q)) for _, q in todo)
    print(f"{len(asked)} questions x {args.repeats}: {len(done)} replies on file, {len(todo)} calls to make "
          f"({size} characters) to {args.model} at {args.url}")
    if not args.send or not todo:
        print("nothing sent" + ("" if args.send else "; add --send to send them"))
        return 0
    from openai import OpenAI

    client = OpenAI(base_url=args.url, api_key=os.environ["MOONSHOT_API_KEY"], max_retries=5, timeout=1800)
    failed, tokens = 0, {"prompt_tokens": 0, "completion_tokens": 0}
    with (ThreadPoolExecutor(args.at_once) as pool, open(args.replies, "a", encoding="utf-8") as f,
          open(args.replies.with_suffix(".raw.jsonl"), "a", encoding="utf-8") as raw):
        calls = {pool.submit(ask_kimi, client, args.model, args.effort, paper(args.exam, q)): (k, q) for k, q in todo}
        for call in as_completed(calls):
            k, q = calls[call]
            (name, _), = q["questions"].items()
            try:
                got = call.result()
                raw.write(json.dumps({"id": q["id"], "repeat": k, **got}, ensure_ascii=False) + "\n")
                raw.flush()
                for kind in tokens:
                    tokens[kind] += got.get("usage", {}).get(kind, 0)
                row = {"id": q["id"], "repeat": k, **read_reply(name, got.pop("text")), "effort": args.effort, **got}
                del row["thinking"]
            except Exception as error:                      # one bad call must not lose the others
                failed += 1
                print(f"  {q['id']} #{k}: {type(error).__name__}: {str(error)[:300]}", file=sys.stderr)
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {q['id']} #{k}: {row[name]} {row['probability']} % ({row['seconds']} s)")
    print(f"{len(todo) - failed} replies -> {args.replies}; tokens in {tokens['prompt_tokens']}, "
          f"out {tokens['completion_tokens']}" + (f"; {failed} failed, run again" if failed else ""))
    return bool(failed)


def plain_rule(exam: str, state: dict) -> bool:
    """The rule a model has to beat; data/<exam>/README.md says where its limits come from."""
    if exam == "jev_b":
        return state["on_the_learned_surface"]["two_sides_lead_to"] == "reactants and products"
    return (max(b["times_normal"] for b in state["bonds_that_must_change"]) <= 2.4
            and state["bonds_that_must_not_change"]["most_stretched"]["times_normal"] <= 1.15)


def plain_answers(exam: str) -> dict[str, dict[str, bool]]:
    """What the ways of not thinking would answer."""
    key, asked = answers(exam), questions(exam)
    common = 2 * sum(key.values()) > len(key)
    by_reaction: dict[str, list[bool]] = {}
    for q in asked:
        by_reaction.setdefault(q["id"].split("/")[0], []).append(key[q["id"]])
    return {"plain rule": {q["id"]: plain_rule(exam, q["state"]) for q in asked},
            f"always {'yes' if common else 'no'}": {q["id"]: common for q in asked},
            "knows the reaction only": {q["id"]: 2 * sum(v := by_reaction[q["id"].split("/")[0]]) >= len(v)
                                        for q in asked}}


def short(question_id: str) -> str:
    return question_id.split("_")[0] + " " + question_id.split("/")[1]


def in_order(key: dict[str, bool], score: dict[str, float]) -> tuple[float, int]:
    """Within one reaction, how often a right guess outranks a wrong one: (pairs in order, pairs). A tie is half."""
    pairs = [(good, bad) for good in key for bad in key
             if key[good] and not key[bad] and good.split("/")[0] == bad.split("/")[0]]
    return sum((score[g] > score[b]) + (score[g] == score[b]) / 2 for g, b in pairs), len(pairs)


def dft_runs(asked: list[dict], key: dict[str, bool], said: dict[str, bool]) -> int:
    """How many structures go through DFT before each reaction's lowest barrier that passes is found, when those
    said to pass go first and each group keeps today's order, lowest barrier first. Lowest is by the learned surface;
    DFT finds the same structure lowest in all four reactions."""
    line: dict[str, list[tuple[bool, int, bool]]] = {}
    for q in asked:
        place = int(q["state"]["on_the_learned_surface"]["place_in_line"].split()[0])
        line.setdefault(q["id"].split("/")[0], []).append((not said[q["id"]], place, key[q["id"]]))
    runs = 0
    for waiting in line.values():
        best = min(place for _, place, passes in waiting if passes)
        runs += [place for _, place, _ in sorted(waiting)].index(best) + 1
    return runs


def mark(args) -> int:
    key, asked = answers(args.exam), questions(args.exam)
    (name, _), = asked[0]["questions"].items()
    sat: dict[tuple[str, int], dict[str, dict]] = {}
    for path in args.replies:
        for r in replies(path):
            sat.setdefault((r["model"], r["repeat"]), {})[r["id"]] = r
    settled = {i: a for i, a in key.items() if i not in UNSETTLED[args.exam]}
    in_line = args.exam == "jev_b"

    print(f"| examinee | right of {len(key)} | right of the {len(settled)} settled | pairs in order |"
          f"{' DFT runs |' * in_line} good ones refused | bad ones let through |\n" + "|---" * (6 + in_line) + "|")

    def line(who: str, said: dict[str, bool], score: dict[str, float]) -> None:
        wrong = [i for i in key if said[i] != key[i]]
        pairs, of = in_order(key, score)
        print(f"| {who} | {len(key) - len(wrong)} | {sum(said[i] == settled[i] for i in settled)} | {pairs:g} of {of} |"
              f"{f' {dft_runs(asked, key, said)} |' if in_line else ''} "
              f"{', '.join(short(i) for i in wrong if key[i]) or 'none'} | "
              f"{', '.join(short(i) for i in wrong if not key[i]) or 'none'} |")

    part = []
    for (model, k), row in sorted(sat.items()):
        if set(row) >= set(key):
            line(f"{model} #{k}", {i: row[i][name] for i in key}, {i: chance(name, row[i]) for i in key})
        else:
            part.append((model, k, row))
    for who, said in plain_answers(args.exam).items():
        line(who, said, said)
    for model, k, row in part:
        print(f"\n{model} #{k} sat {len(row)} questions only: {sum(row[i][name] == key[i] for i in row)} right")

    mixed = [rx for rx in dict.fromkeys(i.split("/")[0] for i in key)
             if len({a for i, a in key.items() if i.startswith(rx + "/")}) == 2]
    print("\nprobabilities in the reactions that have both kinds (* is a right guess):")
    for (model, k), row in sorted(sat.items()):
        for rx in mixed:
            ranked = sorted((i for i in row if i.startswith(rx + "/")), key=lambda i: -chance(name, row[i]))
            if ranked:
                print(f"  {model} #{k} {rx.split('_')[0]}: " + ", ".join(
                    f"{i.split('/')[1]}{'*' * key[i]} {chance(name, row[i])}" for i in ranked))
    for model in sorted({m for m, _ in sat}):
        seen = {i: [row[i] for (m, _), row in sorted(sat.items()) if m == model and i in row] for i in key}
        often = {i: v for i, v in seen.items() if len(v) > 1}
        if often:
            moved = [i for i, v in often.items() if len({r[name] for r in v}) > 1]
            spread = [max(p) - min(p) for p in ([chance(name, r) for r in v] for v in often.values())]
            print(f"\n{model}: same answer every time on {len(often) - len(moved)} of {len(often)}"
                  f"{'; changed on ' + ', '.join(map(short, moved)) if moved else ''}. Probability moved by "
                  f"{statistics.median(spread):g} (median), {max(spread)} at most.")
        turned = sum(chance(name, r) != r["probability"] for v in seen.values() for r in v)
        if turned:
            print(f"{model}: {turned} probabilities contradicted their own answer and were turned around.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    todo = parser.add_subparsers(dest="todo", required=True)
    for word in ("papers", "ask", "mark"):
        sub = todo.add_parser(word)
        sub.add_argument("exam", choices=sorted(PAPERS))
        if word == "ask":
            sub.add_argument("replies", type=Path, help="jsonl file to add the replies to")
            sub.add_argument("--send", action="store_true", help="really send the papers out")
            sub.add_argument("--repeats", type=int, default=2, help="how many times each question is asked (2)")
            sub.add_argument("--first", type=int, default=1, help="number of the first repeat")
            sub.add_argument("--only", nargs="+", metavar="RXN", help="these reactions only, such as rxn3 rxn7")
            sub.add_argument("--model", default="kimi-k3")
            sub.add_argument("--url", default="https://api.moonshot.ai/v1")
            sub.add_argument("--effort", default="max", choices=("low", "high", "max"))
            sub.add_argument("--at-once", type=int, default=3, help="calls in flight")
        if word == "mark":
            sub.add_argument("replies", type=Path, nargs="*", help="jsonl files that `ask` wrote")
    args = parser.parse_args()
    if args.todo == "papers":
        for q in questions(args.exam):
            print(f"=== {q['id']} (not part of the paper)\n{paper(args.exam, q)}")
        return 0
    return {"ask": ask, "mark": mark}[args.todo](args)


if __name__ == "__main__":
    raise SystemExit(main())
