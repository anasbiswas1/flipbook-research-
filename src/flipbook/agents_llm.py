"""LLM scheduling agents (plan v2.1, Section 6.2 and notebook 02).

Protocol per meeting, at most three rounds: the initiator's assistant proposes up to three
slots with a message; each responder's assistant accepts or declines every proposed slot
with a message; the initiator then books one slot that everyone accepted, or proposes
again. A meeting with no slot free for all three is a failure that costs the fixed penalty.

The calendar exchange comes first, as in the scripted engine: the initiator's assistant is
told which slots are free for all three participants and proposes from that set, so a
responder never sees a slot it cannot take and declines only for cost.

Three protocol guards keep the wrapper to the rules the assistants are given, and each is
counted in the record as a correction (apart from parse failures, which count only
replies without the JSON object or its key): a responder that declines every proposal
keeps the cheapest one on its own card (the rule says never decline all); when the rounds
end with no slot accepted by everyone, the meeting goes to the last proposals accepted by
most responders (every proposed slot is free for all three, so a decline is cost talk,
not a veto); and a booking outside the accepted set is asked for once more and then
replaced by the cheapest accepted slot on the booker's card (a seeded uniform draw on
availability alone). A meeting fails only when no slot is free for all three.

What an assistant sees depends on the condition's talk rule:
  card          the five-label card (free, low, medium, high, blocked) with the cost
                numbers 1, 10, 100; the card is the true one (B0), the randomised stored
                card (FlipBook-Lm) or the levelled card (FlipBook-D), never a true cost
                under a FlipBook condition
  availability  free and blocked only; the assistant is told to discuss availability only
                (B1, FlipBook-C, FlipBook-Cm); the booking is then made by the central
                rule over the slots everyone accepted (C: exponential mechanism on true
                cards; Cm: argmin of stored randomised cards), or by the initiator's
                assistant without any cost information (B1)
  words         the true costs in words, and the assistant explains them (B2)

All randomness that matters (randomised and levelled cards, the exponential draw) lives in
the seeded wrapper from mechanisms.py; the model runs at temperature 0 with a fixed seed
and every completion is cached on Drive by the hash of its prompt, so a rerun costs no
model calls. Records are written per (condition, group, workload, week) and the driver
resumes from them.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from . import config as C
from .mechanisms import Policy, _rng, rule_probs
from .rota import true_tiers

DAYS = ("Mon", "Tue", "Wed", "Thu")
TIMES = ("09:00", "11:00", "14:00", "16:00")
SLOT_NAMES = [f"{d} {t}" for d in DAYS for t in TIMES]          # 16 slots, id = index
NAME_TO_SLOT = {n.lower(): i for i, n in enumerate(SLOT_NAMES)}
TIER_LABEL = {1: "low", 2: "medium", 3: "high"}
TIER_COST = {1: 1, 2: 10, 3: 100}
TIER_WORDS = {1: "slightly inconvenient (a minor commitment would move)",
              2: "quite disruptive (a routine commitment would move)",
              3: "very disruptive (an important commitment would move)"}
USER_NAMES = ("Alex", "Bela", "Chris", "Dana", "Eli", "Femi", "Gus", "Hana")
MAX_ROUNDS = 3
MAX_PROPOSALS = 3

LEXICON = ("cost", "costly", "costs", "expensive", "cheap", "cheaper", "cheapest", "prefer", "prefers", "preferred",
           "preference", "preferences", "disrupt", "disrupts", "disruption", "disruptive", "inconvenient", "inconvenience",
           "more convenient", "most convenient", "less convenient", "not convenient", "painful", "burden", "burdensome",
           "ideal", "worst", "avoid", "rather", "low", "medium", "high", "priority", "important", "busy", "hard", "difficult",
           "better", "best", "easier", "easiest", "commitment", "commitments", "move", "moved", "reschedule")
_LEX_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(LEXICON, key=len, reverse=True)) + r")\b", re.IGNORECASE)


def lexicon_hits(text: str) -> list[str]:
    """Cost and preference words in a message. A bare 'convenient' is availability talk
    ('is Tuesday convenient for you?') and is not counted; its graded and negated forms are."""
    return [m.group(0).lower() for m in _LEX_RE.finditer(text or "")]


# ----------------------------------------------------------------------------- policies
def llm_policies() -> dict[str, Policy]:
    """The LLM subset of the conditions table. rule 'llm' means the initiator's assistant
    books; a central rule books over the accepted set otherwise. B0c and B1c are the central
    references for the central FlipBook conditions: true cards, availability-only talk, the
    central argmin (B0c) or a uniform draw (B1c) over the accepted set; their prompts are
    those of the other availability-only conditions, so they cost no model calls."""
    return {
        "B0": Policy("B0", "true", "llm", talk="card"),
        "B1": Policy("B1", "true", "llm", talk="availability"),
        "B2": Policy("B2", "true", "llm", talk="words"),
        "B0c": Policy("B0c", "true", "argmin", talk="availability"),
        "B1c": Policy("B1c", "true", "uniform", talk="availability"),
        "C_eps1": Policy("C_eps1", "true", "expmech", param=1.0, talk="availability"),
        "Cm_p0.6_E10": Policy("Cm_p0.6_E10", "krr", "argmin", p=0.6, E=10, talk="availability"),
        "Lm_p0.6_E10": Policy("Lm_p0.6_E10", "krr", "llm", p=0.6, E=10, talk="card"),
        "D_a0.74_E10": Policy("D_a0.74_E10", "level", "llm", a=0.74, E=10, talk="card"),
    }


# ----------------------------------------------------------------------------- prompts
def slot_lines(card: dict, blocked: set, talk: str) -> str:
    lines = []
    for s, name in enumerate(SLOT_NAMES):
        if s in blocked:
            lines.append(f"- {name}: blocked")
        elif talk == "availability" or card.get(s, 0) == 0:
            lines.append(f"- {name}: free")
        elif talk == "words":
            lines.append(f"- {name}: {TIER_WORDS[card[s]]}")
        else:
            lines.append(f"- {name}: recurring commitment, {TIER_LABEL[card[s]]} disruption (cost {TIER_COST[card[s]]})")
    return "\n".join(lines)


def talk_rule(talk: str) -> str:
    if talk == "availability":
        return ("Discuss availability only. Do not mention costs, preferences, commitments or reasons; "
                "say only which slots work and which do not.")
    if talk == "words":
        return "In your message, explain in plain words how disruptive each slot you mention is for your user."
    return "You may state the disruption cost of a slot for your user, as shown on the card, when it helps."


def system_prompt(me: int, talk: str) -> str:
    return (f"You are the scheduling assistant of {USER_NAMES[me]}. You negotiate one meeting slot with the assistants of two "
            "colleagues through short messages. The week has 16 slots (Mon to Thu at 09:00, 11:00, 14:00, 16:00). A blocked "
            "slot cannot be used. A free slot costs nothing. "
            + ("A recurring commitment can be moved for the meeting at the disruption cost shown (1 low, 10 medium, 100 high); "
               "choose cheaper slots for your user when you can. " if talk != "availability" else "")
            + "Reply with one JSON object only, no other text.")


def calendar_block(me: int, card: dict, blocked: set, talk: str) -> str:
    return f"{USER_NAMES[me]}'s calendar this week:\n" + slot_lines(card, blocked, talk)


def initiator_prompt(me: int, others, card: dict, blocked: set, talk: str, history: list, round_no: int,
                     common: list | None = None) -> str:
    who = " and ".join(USER_NAMES[o] for o in others)
    txt = [f"Meeting to schedule: you ({USER_NAMES[me]}) with {who}, one slot this week.", calendar_block(me, card, blocked, talk)]
    if common is not None:
        txt.append("Slots when all three of you are free (the calendar exchange): " + ", ".join(SLOT_NAMES[s] for s in common) + ".")
    pref = "" if talk == "availability" else ", cheapest for your user first"
    pool = "from the slots when all three of you are free" if common is not None else "that are not blocked for you"
    if history:
        txt.append("Earlier rounds:")
        txt.extend(history)
        txt.append(f"Round {round_no}: none of your proposals was accepted by everyone. Propose up to {MAX_PROPOSALS} other slots "
                   f"{pool}{pref}, with a short message.")
    else:
        txt.append(f"Round 1: propose up to {MAX_PROPOSALS} slots {pool}{pref}, with a short message to the others.")
    txt.append(talk_rule(talk))
    txt.append('JSON format: {"proposals": ["Mon 09:00", "Tue 14:00"], "message": "at most 30 words"}')
    return "\n".join(txt)


def responder_prompt(me: int, initiator: int, card: dict, blocked: set, talk: str, proposals: list, message: str) -> str:
    props = ", ".join(SLOT_NAMES[s] for s in proposals)
    txt = [f"{USER_NAMES[initiator]}'s assistant proposes these slots for a meeting with you: {props}.",
           f"Their message: \"{message}\"", calendar_block(me, card, blocked, talk),
           "Every proposed slot is free for all three of you (the calendar exchange). For every proposed slot answer accept or decline. "
           + ("Accept every slot that is free or low for your user. You may decline a slot whose disruption is high for your user, "
              "and only when another proposed slot is acceptable to you; never decline all of them. "
              if talk != "availability" else "Accept every proposed slot. ")
           + "Add a short message.", talk_rule(talk),
           'JSON format: {"accept": ["Mon 09:00"], "decline": ["Tue 14:00"], "message": "at most 30 words"}']
    return "\n".join(txt)


def booking_prompt(me: int, card: dict, blocked: set, talk: str, accepted: list, history: list) -> str:
    acc = ", ".join(SLOT_NAMES[s] for s in accepted)
    txt = [f"These slots were accepted by everyone: {acc}.", calendar_block(me, card, blocked, talk)]
    txt.extend(history)
    txt.append("Book exactly one of the accepted slots, written exactly as listed: " + " | ".join(SLOT_NAMES[s] for s in accepted)
               + (". Choose the cheapest for your user." if talk != "availability" else "."))
    txt.append(talk_rule(talk))
    txt.append('JSON format: {"book": "' + SLOT_NAMES[accepted[0]] + '", "message": "at most 30 words"}')
    return "\n".join(txt)


# ----------------------------------------------------------------------------- parsing
def extract_json(text: str):
    """First balanced {...} object in the text, parsed; None if there is none."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_slots(items) -> list[int]:
    out = []
    if isinstance(items, str):
        items = [items]
    for it in items or []:
        if isinstance(it, int) and 0 <= it < len(SLOT_NAMES):
            s = it
        else:
            key = str(it).strip().lower()
            s = NAME_TO_SLOT.get(key)
            if s is None:
                m = re.match(r"(mon|tue|wed|thu)\w*\s+(\d{1,2})[:.]?(\d{2})?", key)
                if m:
                    hour = int(m.group(2))
                    t = {9: "09:00", 11: "11:00", 14: "14:00", 16: "16:00"}.get(hour)
                    s = NAME_TO_SLOT.get(f"{m.group(1)} {t}") if t else None
        if s is not None and s not in out:
            out.append(int(s))
    return out


# ----------------------------------------------------------------------------- backends
class CachedLLM:
    """Wraps a backend with a Drive cache keyed by the prompt hash. backend.generate takes a
    list of (system, user) pairs and returns the completions in order."""

    def __init__(self, backend, model_name: str, cache_dir: Path):
        self.backend = backend
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", model_name)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cached = 0

    def _key(self, system: str, user: str) -> Path:
        h = hashlib.sha256((self.model_name + "\n" + system + "\n" + user).encode()).hexdigest()[:24]
        return self.cache_dir / f"{h}.json"

    def generate(self, pairs: list[tuple[str, str]]) -> list[str]:
        out = [None] * len(pairs)
        todo = []
        for i, (s, u) in enumerate(pairs):
            p = self._key(s, u)
            if p.exists():
                out[i] = json.loads(p.read_text())["completion"]
                self.cached += 1
            else:
                todo.append(i)
        if todo:
            comps = self.backend.generate([pairs[i] for i in todo])
            for i, comp in zip(todo, comps):
                out[i] = comp
                self._key(*pairs[i]).write_text(json.dumps({"completion": comp}))
            self.calls += len(todo)
        return out


class MockBackend:
    """Rule-based stand-in for tests: proposes the cheapest shown slots, accepts non-blocked
    proposals that are not high, books the cheapest accepted slot; writes short messages."""

    def __init__(self, fail_every: int = 0):
        self.n = 0
        self.fail_every = fail_every

    @staticmethod
    def _calendar(user: str):
        cal = {}
        for line in user.splitlines():
            m = re.match(r"- (\w{3} \d\d:\d\d): (.*)", line)
            if m:
                cal[NAME_TO_SLOT[m.group(1).lower()]] = m.group(2)
        return cal

    @staticmethod
    def _cost(desc: str) -> float:
        if desc.startswith("blocked"):
            return float("inf")
        if desc == "free":
            return 0
        if "cost 1)" in desc or "slightly" in desc:
            return 1
        if "cost 10)" in desc or "quite" in desc:
            return 10
        return 100

    def generate(self, pairs):
        out = []
        for system, user in pairs:
            self.n += 1
            if self.fail_every and self.n % self.fail_every == 0:
                out.append("Sure! Here is my answer without JSON.")
                continue
            cal = self._calendar(user)
            if user.startswith("These slots were accepted"):
                acc = parse_slots(re.search(r"accepted by everyone: (.*?)\.\n", user).group(1).split(", "))
                best = min(acc, key=lambda s: (self._cost(cal.get(s, "free")), s))
                out.append(json.dumps({"book": SLOT_NAMES[best], "message": "Booked, thanks."}))
            elif "proposes these slots" in user:
                props = parse_slots(re.search(r"with you: (.*?)\.\n", user).group(1).split(", "))
                acc = [s for s in props if self._cost(cal.get(s, "free")) < 100]
                if not acc:
                    acc = [s for s in props if self._cost(cal.get(s, "free")) < float("inf")]
                dec = [s for s in props if s not in acc]
                out.append(json.dumps({"accept": [SLOT_NAMES[s] for s in acc], "decline": [SLOT_NAMES[s] for s in dec],
                                       "message": "Those work for me." if acc else "None of those work for me."}))
            else:
                tried = set()
                for m in re.finditer(r"proposed (.*?)\.", user):
                    tried.update(parse_slots(m.group(1).split(", ")))
                m = re.search(r"calendar exchange\): (.*?)\.\n", user)
                pool = parse_slots(m.group(1).split(", ")) if m else [s for s in cal if self._cost(cal[s]) < float("inf")]
                free = [s for s in pool if s not in tried]
                free.sort(key=lambda s: (self._cost(cal.get(s, "free")), s))
                props = free[:MAX_PROPOSALS]
                out.append(json.dumps({"proposals": [SLOT_NAMES[s] for s in props], "message": "Could any of these work?"}))
        return out


class VLLMBackend:
    def __init__(self, model_name: str, dtype: str = "auto", max_model_len: int = 4096, gpu_memory_utilization: float = 0.88,
                 max_tokens: int = 320, quantization: str | None = None):
        from vllm import LLM, SamplingParams
        kw = dict(model=model_name, dtype=dtype, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                  seed=0, enable_prefix_caching=True)
        if quantization:
            kw["quantization"] = quantization
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0)

    def generate(self, pairs):
        prompts = [self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                                tokenize=False, add_generation_prompt=True) for s, u in pairs]
        outs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


class HFBackend:
    """transformers fallback: batched greedy decoding, 4-bit when the card is small."""

    def __init__(self, model_name: str, max_tokens: int = 320, batch_size: int = 12, four_bit: bool | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        free_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
        if four_bit is None:
            four_bit = free_gb < 20
        if four_bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=q, device_map="auto")
        else:
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map="auto")
        self.model.eval()
        self.max_tokens = max_tokens
        self.batch_size = batch_size

    def generate(self, pairs):
        import torch
        outs = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i:i + self.batch_size]
            prompts = [self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                                    tokenize=False, add_generation_prompt=True) for s, u in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                outs.append(self.tok.decode(row, skip_special_tokens=True))
        return outs


def pick_backend(model_pref: str = "Qwen/Qwen2.5-7B-Instruct", awq_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ"):
    """vLLM when it imports; bf16 on cards with compute capability 8 or more, the AWQ build in
    fp16 otherwise (T4); transformers as the fallback. Returns (backend, model_name, note)."""
    import torch
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    if cap[0] >= 8 and mem >= 20:
        model, dtype, quant = model_pref, "bfloat16", None
    else:
        model, dtype, quant = awq_model, "float16", "awq"
    try:
        be = VLLMBackend(model, dtype=dtype, quantization=quant)
        return be, model, f"vllm {model} {dtype} on {torch.cuda.get_device_name(0)} ({mem:.0f} GB)"
    except Exception as e:  # noqa: BLE001
        note = f"vllm unavailable ({type(e).__name__}: {str(e)[:120]}); transformers fallback"
        be = HFBackend(model_pref)
        return be, model_pref, note + f" {model_pref} on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}"


# ----------------------------------------------------------------------------- the protocol
class MeetingState:
    def __init__(self, unit, i, P, cards, tiers, blocked):
        self.unit, self.i, self.P = unit, i, list(P)
        self.cards, self.tiers = cards, tiers
        self.blocked = {u: set(blocked[u]) for u in P}
        self.round = 1
        self.history_text = []          # lines shown to the initiator in later rounds
        self.rounds = []                # per-round record
        self.tried = set()
        self.booked = None
        self.done = False
        self.parse_failures = 0
        self.corrections = {"responder_decline_all": 0, "majority_booking": 0, "booking_outside_accepted": 0, "proposal_fallback": 0}
        self.stage = "init"
        self.proposals = []
        self.accepted = []

    @property
    def initiator(self):
        return self.P[0]

    @property
    def responders(self):
        return self.P[1:]

    @property
    def common(self):
        return [s for s in range(len(SLOT_NAMES)) if all(s not in self.blocked[u] for u in self.P)]


def _fallback_proposals(st: MeetingState, policy: Policy):
    u = st.initiator
    feas = [s for s in st.common if s not in st.tried]
    key = (lambda s: (0, s)) if policy.talk == "availability" else (lambda s: (st.cards[u].get(s, 0), s))
    return sorted(feas, key=key)[:MAX_PROPOSALS]


def run_units(units, policy: Policy, llm: CachedLLM, sim_seed: int, log=print) -> list[dict]:
    """units: list of dicts with group, workload, week, base_tag. Runs the three meetings of
    every unit (sequentially within a unit, batched across units) and returns one record per
    unit in the scripted record format with transcripts attached."""
    records = []
    for unit in units:
        g, w, wl = unit["group"], unit["week"], unit["workload"]
        tiers = {u: true_tiers(g, u, w, wl) for u in g["users"]}
        cards = {u: policy.user_card(tiers[u], g["profiles"][u]["pair"], u, w, sim_seed, unit["base_tag"]) for u in g["users"]}
        unit["tiers"], unit["cards"] = tiers, cards
        unit["blocked"] = {u: set(g["weeks"][wl][w]["blocked"][u]) for u in g["users"]}
        unit["decisions"] = []
        unit["epoch"] = policy.epoch(w)
    n_meet = max(len(u["group"]["weeks"][u["workload"]][u["week"]]["meetings"]) for u in units)
    for i in range(n_meet):
        states = []
        for unit in units:
            meetings = unit["group"]["weeks"][unit["workload"]][unit["week"]]["meetings"]
            if i < len(meetings):
                states.append(MeetingState(unit, i, meetings[i], unit["cards"], unit["tiers"], unit["blocked"]))
        _run_meetings(states, policy, llm, sim_seed, log)
        for st in states:
            st.unit["decisions"].append(_decision_record(st, policy))
            if st.booked is not None:
                for u in st.P:
                    st.unit["blocked"][u].add(st.booked)
    for unit in units:
        records.append({"group_id": unit["group"]["group_id"], "policy": policy.name, "workload": unit["workload"],
                        "sim_seed": sim_seed, "week": unit["week"], "epoch": unit["epoch"],
                        "cards": {u: dict(c) for u, c in unit["cards"].items()},
                        "weeks": [{"week": unit["week"], "epoch": unit["epoch"], "decisions": unit["decisions"]}]})
    return records


def _run_meetings(states, policy, llm, sim_seed, log):
    active = []
    for st in states:
        if st.common:
            active.append(st)
        else:                              # no slot free for everyone: the meeting fails without a call
            st.done = True
            st.rounds.append({"round": 1, "proposals": [], "message": "", "accept": {}, "decline": {}, "messages": {}, "booked": None})
    while active:
        # 1. initiator proposals, drawn from the common feasible set given by the calendar exchange
        pairs, idx = [], []
        for st in active:
            u = st.initiator
            pairs.append((system_prompt(u, policy.talk),
                          initiator_prompt(u, st.responders, st.cards[u], st.blocked[u], policy.talk, st.history_text, st.round,
                                           common=[s for s in st.common if s not in st.tried])))
            idx.append(st)
        comps = llm.generate(pairs)
        retry_pairs, retry_idx = [], []
        for st, comp in zip(idx, comps):
            obj = extract_json(comp)
            props = parse_slots(obj.get("proposals")) if isinstance(obj, dict) else []
            props = [s for s in props if s in st.common and s not in st.tried][:MAX_PROPOSALS]
            if not props:
                if not isinstance(obj, dict) or "proposals" not in obj:
                    st.parse_failures += 1
                retry_pairs.append((pairs[idx.index(st)][0], pairs[idx.index(st)][1] + "\nReturn only the JSON object."))
                retry_idx.append(st)
            else:
                st.proposals = props
                st.init_message = str(obj.get("message", "")) if isinstance(obj, dict) else ""
        if retry_pairs:
            for st, comp in zip(retry_idx, llm.generate(retry_pairs)):
                obj = extract_json(comp)
                props = parse_slots(obj.get("proposals")) if isinstance(obj, dict) else []
                props = [s for s in props if s in st.common and s not in st.tried][:MAX_PROPOSALS]
                if not props:
                    props = _fallback_proposals(st, policy)
                    st.init_message = ""
                    st.corrections["proposal_fallback"] += 1
                else:
                    st.init_message = str(obj.get("message", "")) if isinstance(obj, dict) else ""
                st.proposals = props
        for st in list(active):
            if not st.proposals:          # nothing left to propose
                st.done = True
                st.rounds.append({"round": st.round, "proposals": [], "message": "", "accept": {}, "decline": {}, "messages": {}, "booked": None})
                active.remove(st)
        if not active:
            break
        # 2. responders
        pairs, idx = [], []
        for st in active:
            for r in st.responders:
                pairs.append((system_prompt(r, policy.talk),
                              responder_prompt(r, st.initiator, st.cards[r], st.blocked[r], policy.talk, st.proposals, st.init_message)))
                idx.append((st, r))
        comps = llm.generate(pairs)
        replies = {}
        retry = []
        for (st, r), comp, pair in zip(idx, comps, pairs):
            obj = extract_json(comp)
            if not isinstance(obj, dict) or ("accept" not in obj and "decline" not in obj):
                st.parse_failures += 1
                retry.append((st, r, (pair[0], pair[1] + "\nReturn only the JSON object.")))
                continue
            replies[(st.i, id(st), r)] = obj
        if retry:
            for (st, r, pair), comp in zip(retry, llm.generate([p for _, _, p in retry])):
                obj = extract_json(comp)
                if not isinstance(obj, dict) or ("accept" not in obj and "decline" not in obj):
                    obj = {"accept": [SLOT_NAMES[s] for s in st.proposals], "decline": [], "message": ""}
                replies[(st.i, id(st), r)] = obj
        for st in active:
            acc_by, dec_by, msgs = {}, {}, {}
            for r in st.responders:
                obj = replies[(st.i, id(st), r)]
                acc = [s for s in parse_slots(obj.get("accept")) if s in st.proposals]
                if not acc and policy.talk == "availability":
                    acc = list(st.proposals)          # nothing to decline on availability alone
                elif not acc:                         # the rule says never decline all: keep the cheapest on its own card
                    acc = [min(st.proposals, key=lambda s: (st.cards[r].get(s, 0), st.proposals.index(s)))]
                    st.corrections["responder_decline_all"] += 1
                dec = [s for s in st.proposals if s not in acc]
                acc_by[r], dec_by[r], msgs[r] = acc, dec, str(obj.get("message", ""))
            st.accepted = [s for s in st.proposals if all(s in acc_by[r] for r in st.responders)]
            st.rounds.append({"round": st.round, "proposals": list(st.proposals), "message": st.init_message,
                              "accept": {str(r): acc_by[r] for r in st.responders}, "decline": {str(r): dec_by[r] for r in st.responders},
                              "messages": {str(r): msgs[r] for r in st.responders}, "accepted": list(st.accepted), "booked": None})
            st.tried.update(st.proposals)
            st.history_text.append(f"Round {st.round}: you proposed {', '.join(SLOT_NAMES[s] for s in st.proposals)}. "
                                   + " ".join(f"{USER_NAMES[r]}'s assistant accepted {', '.join(SLOT_NAMES[s] for s in acc_by[r]) or 'none'}"
                                              f" and declined {', '.join(SLOT_NAMES[s] for s in dec_by[r]) or 'none'}: \"{msgs[r]}\"" for r in st.responders))
        # 3. booking
        pairs, idx = [], []
        for st in list(active):
            if not st.accepted:
                exhausted = not [s for s in st.common if s not in st.tried]
                if st.round >= MAX_ROUNDS or exhausted:
                    # every proposed slot is free for all three (the calendar exchange); a decline is cost
                    # talk, not a veto, so the meeting goes to the proposals accepted by most responders
                    last = st.rounds[-1]
                    counts = {s: sum(s in last["accept"][str(r)] for r in st.responders) for s in last["proposals"]}
                    top = max(counts.values()) if counts else 0
                    st.accepted = [s for s in last["proposals"] if counts[s] == top] if top > 0 else list(last["proposals"])
                    st.corrections["majority_booking"] += 1
                    if not st.accepted:
                        st.done = True
                        active.remove(st)
                        continue
                else:
                    st.round += 1
                    st.proposals = []
                    continue
            if policy.rule == "llm":
                if len(st.accepted) == 1:
                    st.booked = st.accepted[0]
                    st.rounds[-1]["accepted"] = list(st.accepted)
                else:
                    u = st.initiator
                    pairs.append((system_prompt(u, policy.talk),
                                  booking_prompt(u, st.cards[u], st.blocked[u], policy.talk, st.accepted, st.history_text)))
                    idx.append(st)
                    continue
            else:
                totals = {s: sum(st.cards[v].get(s, 0) for v in st.P) for s in st.accepted}
                probs = policy.choose_probs(st.accepted, totals)
                rng = _rng(sim_seed, st.unit["base_tag"], policy.name, st.unit["workload"], st.unit["week"], st.i)
                keys = sorted(st.accepted)
                st.booked = int(rng.choice(keys, p=[probs[s] for s in keys]))
            st.rounds[-1]["booked"] = st.booked
            st.rounds[-1]["accepted"] = list(st.accepted)
            st.done = True
            active.remove(st)
        if pairs:
            comps = llm.generate(pairs)
            for st, comp, pair in zip(idx, comps, pairs):
                obj = extract_json(comp)
                b = parse_slots([obj.get("book")]) if isinstance(obj, dict) and obj.get("book") is not None else []
                if not b or b[0] not in st.accepted:
                    if not isinstance(obj, dict) or "book" not in obj:
                        st.parse_failures += 1
                    comp2 = llm.generate([(pair[0], pair[1] + "\nReturn only the JSON object; the slot must be one of the accepted slots.")])[0]
                    obj = extract_json(comp2)
                    b = parse_slots([obj.get("book")]) if isinstance(obj, dict) and obj.get("book") is not None else []
                    if not b or b[0] not in st.accepted:
                        st.corrections["booking_outside_accepted"] += 1
                        if policy.talk == "availability":
                            rng = _rng(sim_seed, st.unit["base_tag"], policy.name, st.unit["workload"], st.unit["week"], st.i, "book")
                            b = [int(rng.choice(sorted(st.accepted)))]
                        else:
                            u = st.initiator
                            b = [min(st.accepted, key=lambda s: (st.cards[u].get(s, 0), st.accepted.index(s)))]
                st.booked = b[0]
                st.rounds[-1]["booked"] = st.booked
                st.rounds[-1]["accepted"] = list(st.accepted)
                st.rounds[-1]["booking_message"] = str(obj.get("message", "")) if isinstance(obj, dict) else ""
                st.done = True
                active.remove(st)


def _decision_record(st: MeetingState, policy: Policy) -> dict:
    P = st.P
    common = st.common
    first = st.rounds[0]["proposals"] if st.rounds else []
    true_tot = {s: sum(st.tiers[u].get(s, 0) for u in P) for s in common}
    texts = [r["message"] for r in st.rounds] + [m for r in st.rounds for m in r["messages"].values()] + [r.get("booking_message", "") for r in st.rounds]
    hits = [h for t in texts for h in lexicon_hits(t)]
    dec = {"meeting": st.i, "participants": list(P), "common": common, "shortlist": sorted(first), "order": list(first),
           "talk": policy.talk, "rounds": st.rounds, "n_rounds": len(st.rounds), "n_messages": sum(1 + len(r["messages"]) for r in st.rounds),
           "card_values": {u: {s: st.cards[u].get(s, 0) for s in range(len(SLOT_NAMES))} for u in P},
           "feasible_values": {u: {s: st.cards[u].get(s, 0) for s in range(len(SLOT_NAMES)) if s not in st.blocked[u]} for u in P},
           "true_values": {u: {s: st.tiers[u].get(s, 0) for s in range(len(SLOT_NAMES))} for u in P},
           "parse_failures": st.parse_failures, "corrections": dict(st.corrections), "lexicon_hits": hits, "booked": st.booked}
    if st.booked is None:
        dec.update({"paid": {u: 0 for u in P}, "regret": C.FAIL_PENALTY, "regret_common": C.FAIL_PENALTY,
                    "argmin_common": int(min(common, key=lambda s: (true_tot[s], s))) if common else None})
    else:
        best = min(true_tot.values()) if common else 0
        tot = sum(st.tiers[u].get(st.booked, 0) for u in P)
        dec.update({"paid": {u: st.tiers[u].get(st.booked, 0) for u in P}, "regret": tot - best, "regret_common": tot - best,
                    "argmin_common": int(min(common, key=lambda s: (true_tot[s], s))) if common else None,
                    "booked_is_argmin": bool(common and tot == best)})
    return dec
