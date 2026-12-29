"""Pre-phonation Route A wire format. No torch, renderer or cache imports.

The complete override owns the plan (including replacement of CHCF). The motor
track still owns the P2 residual. Neither the nominal input durations nor the
cached_plan_info response are a measurement of resolved sub-frame boundaries.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Protocol

BASE = {"male": 84.5, "female": 168.0}
FS, HOP, HZ, HOP_OUT = 48000, 480, 200, 240
SIDECAR = "base_phys_v5_r73b"
TARGET = "RouteA_v6_p4_P2v3"
_WIDTHS = dict(A=36, open_g=35, jet=35, Av=1, Psub=1, dp=1, f0=1, voicing=1,
               oq=1, skew=1, abduction=1, sharp=1, ph_len=1, or_len=1, art=13,
               son=1, vowel=1, effort_pressure=1, d_asym=1, d_gap=1, closure=1,
               contact=1, tail=1, closure_sharp=1, s_oq=1, s_asym=1, s_asp=1,
               sublingual_area=1, A_vol=36, A_min=36, sheen_ctrl=3)
BASE_PHYS_V5_SLICES = {}
BASE_PHYS_V5_DIM = 0
for _name, _width in _WIDTHS.items():
    BASE_PHYS_V5_SLICES[_name] = (BASE_PHYS_V5_DIM, BASE_PHYS_V5_DIM + _width)
    BASE_PHYS_V5_DIM += _width
SCHEMA = dict(target=TARGET, v5_r73b_200hz_schema=True, control_hz=HZ,
              closed_loop=True, use_aux=True, disable_cavity=True, dim=BASE_PHYS_V5_DIM,
              slices=BASE_PHYS_V5_SLICES, av_scaled=True, abd_unit="cm²")
# p2_motor_model.MAX_AMP / .6 in wire channel order.
MOTOR_LIMIT = (2.5, .25, .12, .25, .2, .2, .6, .45, .35, .35, .25, .15)
INTONATIONS = ("statement", "continuation", "flat", "question", "alternative", "exclamation")


def _json(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _number(x, field):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"invalid {field}: {x!r}")
    return float(x)


def _array(value, field):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"expected {field} array")
    return value


def _stem(uid):
    if not isinstance(uid, str) or not uid.strip() or uid in (".", "..") or any(
            c in uid for c in ("/", "\\", "\0")):
        raise ValueError("unsafe or empty utterance id")
    return uid


def _validate_phrases(phrases):
    if not _array(phrases, "phrases"):
        raise ValueError("empty phrases")
    count = 0
    for i, phrase in enumerate(phrases):
        if not isinstance(phrase, dict) or phrase.get("intonation") not in INTONATIONS:
            raise ValueError(f"invalid phrase {i} intonation")
        pause = _number(phrase.get("pause"), "phrase pause")
        if pause < 0 or (i == len(phrases) - 1 and pause != 0):
            raise ValueError("use nonnegative interior pauses and a separate final tail")
        words = _array(phrase.get("words"), "words")
        segments = _array(phrase.get("segments"), "segments")
        if not segments or not all(isinstance(w, str) and w.strip() for w in words):
            raise ValueError("empty phrase/word")
        ends = 0
        for seg in segments:
            if not isinstance(seg, dict) or not isinstance(seg.get("ipa"), str) or not seg["ipa"]:
                raise ValueError("missing segment IPA")
            end = seg.get("wordEnd", False)
            stress = seg.get("stress", 0)
            if type(end) is not bool or type(stress) is not int or stress not in range(3):
                raise ValueError("invalid wordEnd or stress")
            if seg.get("f0") is not None:
                raise ValueError("pitch belongs only in f0_track")
            ends += end
        if ends != len(words) or not segments[-1].get("wordEnd"):
            raise ValueError("phrase words disagree with wordEnd")
        count += len(segments)
    return count


def pitch_track(hz):
    """Schedule an already dense positive contour at 100 Hz, starting at time zero."""
    return _track([[i / 100, f] for i, f in enumerate(hz)])


def _track(points):
    result = []
    for point in _array(points, "f0_track"):
        if len(_array(point, "f0 point")) != 2:
            raise ValueError("expected [time,hz]")
        t, f = (_number(v, "f0_track") for v in point)
        if t < 0 or f <= 0 or (result and (t - result[-1][0] < .005 or
                not math.isclose(t - result[-1][0], .01, abs_tol=1e-9, rel_tol=0))):
            raise ValueError("require positive Hz at strictly increasing 10 ms knots")
        result.append([t, min(450., max(50., f))])
    if not result:
        raise ValueError("empty f0_track")
    return result


def build_plan_payload(utterance_id, text, body, phrases, seg_durs, f0_track, *,
                       t0, tail, breath_mul_spans=()):
    """Construct a single Rust plan, before assigning a revision-specific cache ID."""
    _stem(utterance_id)
    if body not in BASE or not isinstance(text, str) or not text.strip():
        raise ValueError("expected English text and male/female body")
    t0, tail = _number(t0, "t0"), _number(tail, "tail")
    if min(t0, tail) < 0:
        raise ValueError("negative lead/tail")
    count = _validate_phrases(phrases)
    durs = [_number(d, "seg_durs") for d in _array(seg_durs, "seg_durs")]
    if len(durs) != count or any(d <= .005 for d in durs):
        raise ValueError(f"expected {count} unexpanded seg_durs, each > .005 s")
    spans = []
    for span in _array(breath_mul_spans, "breathMulSpans"):
        if len(_array(span, "breath span")) != 3:
            raise ValueError("expected [begin,end,multiplier]")
        b, e, m = (_number(x, "breathMulSpans") for x in span)
        if b < 0 or e <= b + .008 or not .50 <= m <= 1.52:
            raise ValueError("require breathMulSpans > 8 ms, multiplier in [.50,1.52]")
        spans.append([b, e, m])
    item = dict(id=utterance_id, text=text, body=body, english_speech=True,
                phrases=json.loads(_json(phrases)), seg_durs=durs, rate=1.0, t0=t0, tail=tail,
                f0_hz=BASE[body], f0_track=_track(f0_track), override={"breathMulSpans": spans})
    return {"cmd": "plan", "plans": [item]}


def schedule_phrases(phrases, pauses):
    """Split only at predicted word gaps. Keep original clause ends and intonations."""
    count = sum(len(p["segments"]) for p in phrases)
    if len(pauses) != count:
        raise ValueError("expected one pause slot per parent")
    out = []
    k = 0
    for ph in phrases:
        start = word_start = word = 0
        for j, seg in enumerate(ph["segments"], 1):
            gap = _number(pauses[k], "pause")
            k += 1
            end = j == len(ph["segments"])
            word += int(seg.get("wordEnd", False))
            if gap < 0 or (gap and (not seg.get("wordEnd") or k == count)):
                raise ValueError("illegal inter-word gap")
            if gap or end:
                out.append(dict(segments=ph["segments"][start:j], words=ph["words"][word_start:word],
                                intonation=ph["intonation"] if end else "continuation", pause=gap))
                start, word_start = j, word
        if word != len(ph["words"]):
            raise ValueError("inconsistent phrase words")
    _validate_phrases(out)
    return out


def validate_lengths(samples, plan_frames, phys_frames, *, ordinary=True):
    """Only Rust's ordinary (rounded) endpoint permits an extra 100 Hz knot."""
    if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0
           for n in (samples, plan_frames, phys_frames)):
        raise ValueError("lengths must be positive integers")
    n = (samples + HOP - 1) // HOP
    extra = ordinary and samples % HOP == 0 and plan_frames == n + 1
    if (plan_frames != n and not extra) or phys_frames != (samples + HOP_OUT - 1) // HOP_OUT:
        raise ValueError("100 Hz plan and 200 Hz trace endpoints disagree")


def validate_matched(features, trace, base_phys, *, tail, schema):
    """Check the resolved trace metadata and its packed ordinary block, never old offsets."""
    if any(schema.get(k) != v for k, v in SCHEMA.items()):
        raise ValueError("incompatible base_phys_v5_r73b schema")
    if (trace["fs_out"] != FS or features["dt"] != .01 or features["feat_dim"] != 31 or
            features["n_frames"] != len(features["features"]) or
            any(len(row) != 31 for row in features["features"]) or
            any(trace[k] != features[k] for k in ("stem", "base_f0", "is_female")) or
            trace["base_f0"] != BASE["female" if trace["is_female"] else "male"] or
            trace["body_is_female"] != trace["is_female"]):
        raise ValueError("inconsistent resolved plan/voice")
    if len(base_phys.shape) != 2 or base_phys.shape[1] != BASE_PHYS_V5_DIM:
        raise ValueError("expected [time,218] base_phys")
    n = trace["n_samples_out"]
    if n != math.floor((features["end"] + tail) * FS + .5):
        raise ValueError("different resolved end or tail")
    validate_lengths(n, features["n_frames"], len(base_phys))


class DaemonClient(Protocol):
    def _call(self, payload: dict) -> dict: ...


def call(daemon: DaemonClient, payload):
    reply = daemon._call(payload)
    if reply.get("ok") is not True:
        raise RuntimeError(f"{payload['cmd']} failed: {reply.get('error', 'missing acknowledgement')}")
    return reply


class JsonDaemon:
    """Single-owner, newline JSON client. Also accepts the existing ChimeraDaemon via _call."""
    def __init__(self, command):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf8", bufsize=1)
        try:
            if not self._read().get("ready"):
                raise RuntimeError("missing Chimera ready handshake")
        except BaseException:
            self.close()
            raise

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Chimera exited without a reply")
        return json.loads(line)

    def _call(self, payload):
        self.proc.stdin.write(_json(payload) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class RegisteredPlan:
    utterance_id: str
    plan_id: str
    wire: str
    tuning: str

    def job(self):
        item = json.loads(self.wire)["plans"][0]
        return dict(plan_id=self.plan_id, stem=self.utterance_id, f0_hz=item["f0_hz"],
                    **json.loads(self.tuning))


class ProsodyAdapter:
    def __init__(self, feature_daemon: DaemonClient, trace_daemon: DaemonClient):
        self.feature_daemon, self.trace_daemon = feature_daemon, trace_daemon
        self._registered = set()
        self._frames = {}

    def register(self, payload, *, profile, v2, model_revision, frontend_revision):
        """Register on each live daemon. Recreate the adapter after replacing either daemon."""
        item, = payload["plans"]
        uid, body = item["id"], item["body"]
        expected = build_plan_payload(uid, item["text"], body, item["phrases"], item["seg_durs"],
                                      item["f0_track"], t0=item["t0"], tail=item["tail"],
                                      breath_mul_spans=item["override"]["breathMulSpans"])
        if _json(payload) != _json(expected):
            raise ValueError("payload mutated or contains competing overrides")
        if not model_revision or not frontend_revision:
            raise ValueError("both revisions required")
        base = profile.get("base")
        if base is not None:
            if isinstance(base, dict) and "female" in base:
                base = "female" if _number(base["female"], "female") >= .5 else "male"
            if base != body:
                raise ValueError("profile.base conflicts with body")
        tuning = _json(dict(profile=profile, v2=v2))
        key = _json([expected, tuning, FS, HOP, SIDECAR, model_revision, frontend_revision])
        pid = uid + "-" + hashlib.blake2b(key.encode(), digest_size=16).hexdigest()
        expected["plans"][0]["id"] = pid
        wire = _json(expected)
        if pid not in self._registered:
            for daemon in (self.feature_daemon, self.trace_daemon):
                if call(daemon, json.loads(wire)).get("n") != 1:
                    raise RuntimeError("incomplete plan registration")
                if self.feature_daemon is self.trace_daemon:
                    break
            self._registered.add(pid)
        return RegisteredPlan(uid, pid, wire, tuning)

    def plan_features(self, plan):
        if plan.plan_id not in self._registered:
            raise ValueError("unregistered plan")
        job = plan.job()
        p, = call(self.feature_daemon, dict(cmd="plan_features", jobs=[job],
                                            disable_cavity=True, float=True))["items"]
        item = json.loads(plan.wire)["plans"][0]
        n = p["n_frames"]
        if (p["stem"] != plan.utterance_id or p["base_f0"] != job["f0_hz"] or
                p["is_female"] != (item["body"] == "female") or p["dt"] != .01 or
                n <= 0 or n != math.ceil((p["end"] + item["tail"]) / .01) or
                p["feat_dim"] != 31 or len(p["features"]) != n or
                any(len(x) != 31 or not all(map(math.isfinite, x)) for x in p["features"])):
            raise ValueError("invalid resolved plan features")
        self._frames[plan.plan_id] = n
        return p

    def trace_physics(self, plan, motor_track, out_dir):
        """Return the exact motor values for source reconstruction beside the trace."""
        out_dir = Path(out_dir).resolve()
        if not out_dir.is_relative_to(Path(__file__).resolve().parent):
            raise ValueError("trace output must stay inside prosody_v6")
        if len(motor_track) != self._frames.get(plan.plan_id):
            raise ValueError("regenerate the 12-channel motor on this plan's feature grid")
        motor = []
        for row in motor_track:
            if len(row) != 12:
                raise ValueError("motor width must be 12")
            motor.append([round(max(-m, min(m, _number(v, "motor"))), 4)
                          for v, m in zip(row, MOTOR_LIMIT)])
        job = dict(plan.job(), motor_track_100hz=motor)
        request = dict(cmd="trace_physics", jobs=[job], out_dir=str(out_dir),
                       disable_cavity=True, float=True)
        if call(self.trace_daemon, request).get("n") != 1:
            raise RuntimeError("incomplete physics trace")
        return motor
