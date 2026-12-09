"""
Harbourview Municipal Service Centre: discrete-event simulation (MSE 333 F26 project).

Implements the case and the team's conceptual model (Sections 2.1-2.4, assumptions A1-A15)
as a pure-Python event-scheduling simulation.  Dependencies: numpy, scipy, pandas.

Time unit: minutes.  t = 0 is Monday 00:00; the centre opens at 08:00 Monday, empty.
Run conditions (case): 5 weeks per replication, week 1 = warm-up, statistics from weeks 2-5,
at least 20 replications, common random numbers across alternatives.

Usage
-----
    python service_centre_sim.py                          # all scenarios, 20 replications
    python service_centre_sim.py --scenarios base growth  # selected scenarios
    python service_centre_sim.py --reps 30 --csv reps.csv # write every replication
    python service_centre_sim.py --warmup-check           # week 1 vs weeks 2-5 (base)
    python service_centre_sim.py --trace 1                # event trace for day 1
    python service_centre_sim.py --list                   # list scenarios and budgets
"""
from __future__ import annotations

import argparse
import copy
import heapq
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------------------
# Calendar and codes
# ----------------------------------------------------------------------------------------
DAY = 1440.0
WEEK = 7 * DAY
OPEN, SHIFT_CHANGE, CLOSE = 8 * 60.0, 13 * 60.0, 18 * 60.0
OPEN_HOURS_PER_WEEK = 6 * 10                       # Monday-Saturday, 08:00-18:00

EXPEDITED, ROUTINE, LICENSING, PAYMENTS = 1, 2, 3, 4
CLASSES = (EXPEDITED, ROUTINE, LICENSING, PAYMENTS)
CLASS_NAME = {1: "expedited", 2: "routine", 3: "licensing", 4: "payments"}
DEPT_OF = {1: "permit", 2: "permit", 3: "licensing", 4: "payments"}
COMPLETE, RECORDS, PAYMENT, BOTH = 1, 2, 3, 4      # permit disposition

STAFF = ("clerk", "analyst", "officer", "payclerk")
EQUIPMENT = ("booth", "counter", "photo", "pay_counter")

# queue -> resource it waits for.  Between queues, the request's seize priority decides;
# within a queue, its rank key decides; ties are first come, first served.
QUEUE_RESOURCE = {
    "checkin": "clerk",
    "booth_new": "booth",            # Permit Review waiting area (24 spaces)
    "booth_return": "booth",         # used only when booths are released during referrals
    "analyst_initial": "analyst",    # in a booth, waiting for the initial review
    "analyst_final": "analyst",      # in a booth, waiting for the final review
    "pay": "payclerk",               # Payments and Records waiting area (15 shared spaces)
    "counter_new": "counter",        # Licensing waiting area (18 spaces)
    "counter_return": "counter",     # photo returners, return priority (A3, A9)
    "officer_new": "officer",
    "officer_return": "officer",
    "photo": "photo",
}


# ----------------------------------------------------------------------------------------
# Case data
# ----------------------------------------------------------------------------------------
# Table 2: arrival rates (customers per hour) for blocks 08-11, 11-15, 15-18.
RATE_BLOCKS = [(8 * 60.0, 11 * 60.0), (11 * 60.0, 15 * 60.0), (15 * 60.0, 18 * 60.0)]
RATES = {
    "wk": {ROUTINE: [4.0, 3.0, 2.5], EXPEDITED: [1.2, 0.8, 0.7],
           LICENSING: [7.0, 5.0, 3.0], PAYMENTS: [5.0, 4.0, 2.0]},
    "sat": {ROUTINE: [3.0, 2.0, 1.5], EXPEDITED: [1.0, 0.7, 0.5],
            LICENSING: [6.0, 4.0, 2.0], PAYMENTS: [4.0, 3.0, 1.0]},
}

# Permit disposition after initial review: P(complete, records, payment, both)
DISPOSITION = {ROUTINE: (0.60, 0.20, 0.12, 0.08), EXPEDITED: (0.55, 0.22, 0.13, 0.10)}

# Table 4: current staffing (AM 08-13, PM 13-18), same on weekdays and Saturday.
BASE_SCHEDULE = {
    "analyst": {"wk": (3, 3), "sat": (3, 3)},
    "officer": {"wk": (2, 2), "sat": (2, 2)},
    "payclerk": {"wk": (2, 2), "sat": (2, 2)},
    "clerk": {"wk": (1, 1), "sat": (1, 1)},
}
BASE_EQUIPMENT = {"booth": 4, "counter": 3, "photo": 1, "pay_counter": 2}

WAGE = {"analyst": 62.0, "officer": 48.0, "payclerk": 42.0, "clerk": 34.0}   # $/staffed h
EQUIP_CAPITAL = {"booth": 85_000, "counter": 38_000, "photo": 26_000, "pay_counter": 44_000}
EQUIP_OPERATING = {"booth": 16.0, "counter": 8.0, "photo": 5.0, "pay_counter": 9.0}  # $/open h
BUDGET_CAPITAL_ANNUAL = 120_000
BUDGET_WEEKLY_EXTRA = 9_000


@dataclass
class Config:
    demand_mult: float = 1.0                         # 1.1 = growth scenario
    schedule: dict = field(default_factory=lambda: copy.deepcopy(BASE_SCHEDULE))
    equipment: dict = field(default_factory=lambda: dict(BASE_EQUIPMENT))

    lobby_cap: int = 8
    permit_cap: int = 24
    licensing_cap: int = 18
    payments_cap: int = 15
    p_photo: float = 0.35

    # policy switches (Objective 3)
    analyst_priority: str = "final_first"    # A7.  "initial_first" | "expedited_first"
    release_booth_on_referral: bool = False  # case rule: booth kept during referral
    reserve_booths_expedited: int = 0        # booths routine customers may not take

    renege_interval: float = 1.0             # A15
    expedited_target: float = 10.0           # A1: measured from arrival at the centre

    weeks: int = 5
    warmup_weeks: int = 1

    def pay_counters_needed(self) -> int:
        """A14: every Payments clerk on duty needs a counter."""
        peak = max(max(v) for v in self.schedule["payclerk"].values())
        return max(self.equipment["pay_counter"], peak)


# ----------------------------------------------------------------------------------------
# Costs and budget (deterministic part)
# ----------------------------------------------------------------------------------------
def scheduled_staff_cost(schedule) -> float:
    """Weekly cost of the scheduled shifts (5 h per AM or PM shift)."""
    total = 0.0
    for pos, s in schedule.items():
        hours = 5 * 5 * sum(s["wk"]) + 5 * sum(s["sat"])
        total += hours * WAGE[pos]
    return total


def equipment_costs(cfg: Config) -> dict:
    eq = dict(cfg.equipment)
    eq["pay_counter"] = cfg.pay_counters_needed()
    added = {k: eq[k] - BASE_EQUIPMENT[k] for k in EQUIPMENT}
    assert all(v >= 0 for v in added.values()), "equipment cannot drop below current levels"
    capital = sum(added[k] * EQUIP_CAPITAL[k] for k in EQUIPMENT)
    operating = sum(added[k] * EQUIP_OPERATING[k] * OPEN_HOURS_PER_WEEK for k in EQUIPMENT)
    return {"added": added, "capital_annual": capital, "operating_weekly": operating}


def budget(cfg: Config) -> dict:
    eq = equipment_costs(cfg)
    extra = scheduled_staff_cost(cfg.schedule) - scheduled_staff_cost(BASE_SCHEDULE) + eq["operating_weekly"]
    return {
        "added_capital_annual": eq["capital_annual"],
        "added_weekly_sched": extra,          # staffing + equipment operating, before overtime
        "within_budget": eq["capital_annual"] <= BUDGET_CAPITAL_ANNUAL and extra <= BUDGET_WEEKLY_EXTRA,
    }


# ----------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------
class TimeWeighted:
    """Time-persistent statistic; reset() starts a new collection window (warm-up)."""

    def __init__(self, value=0.0):
        self.t, self.v, self.area, self.max = 0.0, value, 0.0, value

    def set(self, t, v):
        self.area += self.v * (t - self.t)
        self.t, self.v = t, v
        self.max = max(self.max, v)

    def reset(self, t):
        self.set(t, self.v)
        self.area, self.max = 0.0, self.v


class Request:
    __slots__ = ("cust", "spri", "rank", "seq", "then", "queue")

    def __init__(self, cust, spri, rank, seq, then, queue):
        self.cust, self.spri, self.rank, self.seq, self.then, self.queue = cust, spri, rank, seq, then, queue

    @property
    def key(self):
        return (self.spri, self.rank, self.seq)


class Queue:
    def __init__(self, name):
        self.name, self.items, self.tw = name, [], TimeWeighted()

    def add(self, t, req):
        self.items.append(req)
        self.tw.set(t, len(self.items))

    def remove(self, t, req):
        self.items.remove(req)
        self.tw.set(t, len(self.items))

    def __len__(self):
        return len(self.items)


class Resource:
    def __init__(self, name, cap):
        self.name, self.cap, self.busy = name, cap, 0
        self.queues: list[Queue] = []
        self.busy_tw = TimeWeighted()    # units busy
        self.avail_tw = TimeWeighted()   # units available while the centre is staffed


class Customer:
    def __init__(self, cid, cls, t, counted, week):
        self.id, self.cls = cid, cls
        self.arriv_time, self.counted, self.week = t, counted, week
        self.qstart = t
        self.qtime = 0.0
        self.va_time = 0.0
        self.first_serv = None
        self.expedmet = 0
        self.is_referral = False
        self.pay_task = 0
        self.referral_wait = None
        self.holds_booth = False
        self.cipri = 1 if cls == EXPEDITED else 2


# ----------------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------------
class ServiceCentreSim:
    def __init__(self, cfg: Config, seed: int, rep: int, trace_days: float = 0):
        self.cfg, self.trace_days = cfg, trace_days
        self.horizon = cfg.weeks * WEEK
        self.warmup = cfg.warmup_weeks * WEEK
        self.now = 0.0
        self._events: list = []
        self._evseq = itertools.count()
        self._reqseq = itertools.count()
        self._cid = itertools.count(1)

        # Common random numbers: streams depend on (seed, replication, purpose, class) only.
        self.arr_rng = {c: np.random.default_rng([seed, rep, 0, c]) for c in CLASSES}
        self.attr_rng = {c: np.random.default_rng([seed, rep, 1, c]) for c in CLASSES}

        caps = {"clerk": 0, "analyst": 0, "officer": 0, "payclerk": 0,
                "booth": cfg.equipment["booth"], "counter": cfg.equipment["counter"],
                "photo": cfg.equipment["photo"]}
        self.res = {n: Resource(n, k) for n, k in caps.items()}
        self.queues = {q: Queue(q) for q in QUEUE_RESOURCE}
        for q, r in QUEUE_RESOURCE.items():
            self.res[r].queues.append(self.queues[q])

        self.staffed = False
        self.n_active, self.max_active = 0, 0
        self.n_active_tw = TimeWeighted()
        self.close_pending = None
        self.carryover_days = 0
        self.daily = []                                   # (day index, overtime minutes)

        z = lambda: {c: 0 for c in CLASSES}
        self.arrivals, self.completions, self.exped_met = z(), z(), 0
        self.balks: dict[tuple, int] = {}
        self.reneges: dict[tuple, int] = {}
        self.tallies = {k: {c: [] for c in CLASSES}
                        for k in ("first_serv", "qtime", "tis", "va_pct")}
        self.referral_waits = []
        self.weekly = {w: {"done": 0, "exp_met": 0, "exp_den": 0, "tis_sum": 0.0}
                       for w in range(cfg.weeks)}

    # --- engine --------------------------------------------------------------------------
    def schedule_event(self, t, fn, *args):
        heapq.heappush(self._events, (t, next(self._evseq), fn, args))

    def delay(self, cust, dur, then):
        self.schedule_event(self.now + dur, then, cust)

    def log(self, msg):
        if self.now < self.trace_days * DAY:
            d, m = divmod(self.now, DAY)
            print(f"day {int(d)+1} {int(m//60):02d}:{m%60:05.2f}  {msg}")

    # --- resources -----------------------------------------------------------------------
    def nq(self, qname):
        return len(self.queues[qname])

    def _eligible(self, res, req):
        """Booth reservation: routine customers may not take the last k free booths."""
        if res.name == "booth" and req.queue == "booth_new" and req.cust.cls == ROUTINE:
            return res.cap - res.busy > self.cfg.reserve_booths_expedited
        return True

    def _allocate(self, res):
        while res.busy < res.cap:
            best, best_q = None, None
            for q in res.queues:
                for r in q.items:
                    if (best is None or r.key < best.key) and self._eligible(res, r):
                        best, best_q = r, q
            if best is None:
                return
            best_q.remove(self.now, best)
            res.busy += 1
            res.busy_tw.set(self.now, res.busy)
            best.then(best.cust)

    def seize(self, cust, qname, spri, rank, then):
        res = self.res[QUEUE_RESOURCE[qname]]
        self.queues[qname].add(self.now, Request(cust, spri, rank, next(self._reqseq), then, qname))
        self._allocate(res)

    def release(self, rname):
        res = self.res[rname]
        res.busy -= 1
        res.busy_tw.set(self.now, res.busy)
        assert res.busy >= 0
        self._allocate(res)                 # non-preemptive: only free units are reassigned

    def set_capacity(self, rname, cap):
        """Shift change.  A decrease never interrupts service (staff finish the current
        customer); an increase immediately serves waiting customers."""
        res = self.res[rname]
        res.cap = cap
        res.avail_tw.set(self.now, cap if self.staffed else 0)
        self._allocate(res)

    def set_staffed(self, flag):
        self.staffed = flag
        for r in self.res.values():
            r.avail_tw.set(self.now, r.cap if flag else 0)

    # --- calendar ------------------------------------------------------------------------
    @staticmethod
    def daytype(t):
        wd = int(t // DAY) % 7
        return None if wd == 6 else ("wk" if wd < 5 else "sat")

    def rate_per_min(self, cls, t):
        dt, m = self.daytype(t), t % DAY
        if dt is None:
            return 0.0
        for i, (a, b) in enumerate(RATE_BLOCKS):
            if a <= m < b:
                return RATES[dt][cls][i] * self.cfg.demand_mult / 60.0
        return 0.0

    @staticmethod
    def next_boundary(t):
        base, m = (t // DAY) * DAY, t % DAY
        for edge in (OPEN, 11 * 60.0, 15 * 60.0, CLOSE):
            if m < edge:
                return base + edge
        return base + DAY

    def next_arrival_time(self, cls, t):
        """Piecewise-constant Poisson process: a unit exponential is spent across blocks,
        which is the same as restarting the exponential clock at each block boundary."""
        e = self.arr_rng[cls].exponential(1.0)
        while t < self.horizon:
            r, tb = self.rate_per_min(cls, t), self.next_boundary(t)
            if r > 0 and t + e / r < tb:
                return t + e / r
            e -= r * (tb - t)
            t = tb
        return None

    def schedule_arrival(self, cls, t):
        ta = self.next_arrival_time(cls, t)
        if ta is not None:
            self.schedule_event(ta, self.arrive, cls)

    def day_open(self, d):
        if self.close_pending is not None:            # yesterday's customers still here
            self.carryover_days += 1
        self.set_staffed(True)
        dt = self.daytype(d * DAY)
        for pos in STAFF:
            self.set_capacity(pos, self.cfg.schedule[pos][dt][0])

    def shift_change(self, d):
        dt = self.daytype(d * DAY)
        for pos in STAFF:
            self.set_capacity(pos, self.cfg.schedule[pos][dt][1])

    def day_close(self, d):
        self.close_pending = (d, self.now)            # A2: PM staff stay until empty
        self._check_empty()

    def _check_empty(self):
        if self.close_pending is not None and self.n_active == 0:
            d, t_close = self.close_pending
            self.daily.append((d, self.now - t_close))
            self.log(f"centre empty, overtime {self.now - t_close:.1f} min")
            self.close_pending = None
            self.set_staffed(False)

    def start_statistics(self):
        """End of warm-up: clear time-persistent statistics (customer statistics are
        filtered by arrival time instead)."""
        for r in self.res.values():
            r.busy_tw.reset(self.now)
            r.avail_tw.reset(self.now)
        for q in self.queues.values():
            q.tw.reset(self.now)
        self.n_active_tw.reset(self.now)

    # --- customers -----------------------------------------------------------------------
    def sample_attributes(self, c):
        """All attributes sampled at arrival, in a fixed order, for every class (CRN)."""
        g = self.attr_rng[c.cls]
        tri = g.triangular
        pat = {ROUTINE: g.uniform(35, 70), LICENSING: tri(25, 45, 80), PAYMENTS: tri(20, 40, 70)}
        c.patience = pat.get(c.cls, math.inf)
        init_exp, init_rou = tri(8, 14, 24), tri(12, 20, 35)
        c.st = {
            "ci": tri(1, 2, 4),
            "init": init_exp if c.cls == EXPEDITED else init_rou,
            "final": tri(3, 5, 8),
            "records": tri(5, 8, 14),
            "refpay": tri(3, 5, 9),
            "payext": tri(4, 7, 12),
            "licdoc": tri(6, 10, 18),
            "photo": tri(3, 5, 8),
            "licfinal": tri(2, 3, 5),
        }
        u_disp, u_photo = g.random(), g.random()
        probs = DISPOSITION.get(c.cls, (1, 0, 0, 0))
        c.disposition = min(int(np.searchsorted(np.cumsum(probs), u_disp, side="right")) + 1, BOTH)
        c.needs_photo = u_photo < self.cfg.p_photo

    def arrive(self, cls):
        week = int(self.now // WEEK)
        c = Customer(next(self._cid), cls, self.now, self.now >= self.warmup, week)
        self.sample_attributes(c)
        if c.counted:
            self.arrivals[cls] += 1
        self.n_active += 1
        self.max_active = max(self.max_active, self.n_active)
        self.n_active_tw.set(self.now, self.n_active)
        self.log(f"arrive #{c.id} {CLASS_NAME[cls]}")
        self.schedule_arrival(cls, self.now)
        self.checkin(c)

    # check-in ------------------------------------------------------------------------------
    def checkin(self, c):
        if self.nq("checkin") >= self.cfg.lobby_cap:
            return self.balk(c, "lobby")
        c.qstart = self.now
        self.seize(c, "checkin", 2, c.cipri, self._checkin_start)

    def _checkin_start(self, c):
        c.qtime += self.now - c.qstart
        c.va_time += c.st["ci"]
        self.delay(c, c.st["ci"], self._checkin_end)

    def _checkin_end(self, c):
        self.release("clerk")
        {EXPEDITED: self.permit, ROUTINE: self.permit,
         LICENSING: self.licensing, PAYMENTS: self.payments_external}[c.cls](c)

    # Permit Review ------------------------------------------------------------------------
    def _analyst_spri(self, kind, c):
        mode = self.cfg.analyst_priority
        if mode == "final_first":                       # A7
            return 1 if kind == "final" else 2
        if mode == "initial_first":
            return 2 if kind == "final" else 1
        if mode == "expedited_first":                   # expedited initial > final > routine
            if kind == "final":
                return 2
            return 1 if c.cls == EXPEDITED else 3
        raise ValueError(mode)

    def permit(self, c):
        if self.nq("booth_new") >= self.cfg.permit_cap:
            return self.balk(c, "permit")
        c.qstart = self.now
        self.seize(c, "booth_new", 2, c.cls, self._booth_obtained)       # A8 booth first

    def _booth_obtained(self, c):
        c.holds_booth = True
        c.qtime += self.now - c.qstart
        c.qstart = self.now
        self.seize(c, "analyst_initial", self._analyst_spri("initial", c), c.cls, self._initial_start)

    def _initial_start(self, c):
        c.qtime += self.now - c.qstart
        c.first_serv = self.now
        if c.cls == EXPEDITED:
            c.expedmet = int(self.now - c.arriv_time <= self.cfg.expedited_target)
        c.va_time += c.st["init"]
        self.delay(c, c.st["init"], self._initial_end)

    def _initial_end(self, c):
        self.release("analyst")
        if c.disposition == COMPLETE:
            self.release("booth")
            c.holds_booth = False
            return self.served(c)
        c.is_referral = True
        c.pay_task = 1 if c.disposition in (RECORDS, BOTH) else 2
        if self.cfg.release_booth_on_referral:
            self.release("booth")
            c.holds_booth = False
        self.payments_referral(c)

    def permit_return(self, c):
        if not c.holds_booth:
            c.qstart = self.now
            self.seize(c, "booth_return", 1, 0, self._booth_reobtained)
        else:
            self._await_final(c)

    def _booth_reobtained(self, c):
        c.holds_booth = True
        c.qtime += self.now - c.qstart
        self._await_final(c)

    def _await_final(self, c):
        c.qstart = self.now
        self.seize(c, "analyst_final", self._analyst_spri("final", c), 0, self._final_start)

    def _final_start(self, c):
        c.qtime += self.now - c.qstart
        c.va_time += c.st["final"]
        self.delay(c, c.st["final"], self._final_end)

    def _final_end(self, c):
        self.release("analyst")
        self.release("booth")
        c.holds_booth = False
        self.served(c)

    # Payments and Records -----------------------------------------------------------------
    def payments_external(self, c):
        if self.nq("pay") >= self.cfg.payments_cap:     # referrals count (A4)
            return self.balk(c, "payments")
        c.qstart = self.now
        self.seize(c, "pay", 2, 2, self._pay_start)

    def payments_referral(self, c):
        c.qstart = self.now                              # never balks or reneges (A3)
        self.seize(c, "pay", 2, 1, self._pay_start)

    def _pay_start(self, c):
        wait = self.now - c.qstart
        c.qtime += wait
        if not c.is_referral:
            c.first_serv = self.now
            dur = c.st["payext"]
        else:
            if c.referral_wait is None:
                c.referral_wait = wait
            dur = c.st["records"] if c.pay_task == 1 else c.st["refpay"]
        c.va_time += dur
        self.delay(c, dur, self._pay_end)

    def _pay_end(self, c):
        self.release("payclerk")
        if not c.is_referral:
            return self.served(c)
        if c.disposition == BOTH and c.pay_task == 1:
            c.pay_task = 2
            return self.payments_referral(c)
        self.permit_return(c)

    # Licensing ----------------------------------------------------------------------------
    def licensing(self, c):
        if self.nq("counter_new") >= self.cfg.licensing_cap:   # returners not counted (A9)
            return self.balk(c, "licensing")
        c.qstart = self.now
        self.seize(c, "counter_new", 2, 0, self._counter_obtained)

    def _counter_obtained(self, c):
        c.qtime += self.now - c.qstart
        c.qstart = self.now
        self.seize(c, "officer_new", 2, 0, self._doc_start)

    def _doc_start(self, c):
        c.qtime += self.now - c.qstart
        c.first_serv = self.now
        c.va_time += c.st["licdoc"]
        self.delay(c, c.st["licdoc"], self._doc_end)

    def _doc_end(self, c):
        self.release("officer")
        self.release("counter")
        if not c.needs_photo:
            return self.served(c)
        c.qstart = self.now
        self.seize(c, "photo", 2, 0, self._photo_start)

    def _photo_start(self, c):
        c.qtime += self.now - c.qstart
        c.va_time += c.st["photo"]
        self.delay(c, c.st["photo"], self._photo_end)

    def _photo_end(self, c):
        self.release("photo")
        c.qstart = self.now
        self.seize(c, "counter_return", 1, 0, self._ret_counter_obtained)

    def _ret_counter_obtained(self, c):
        c.qtime += self.now - c.qstart
        c.qstart = self.now
        self.seize(c, "officer_return", 1, 0, self._lic_final_start)    # A13

    def _lic_final_start(self, c):
        c.qtime += self.now - c.qstart
        c.va_time += c.st["licfinal"]
        self.delay(c, c.st["licfinal"], self._lic_final_end)

    def _lic_final_end(self, c):
        self.release("officer")
        self.release("counter")
        self.served(c)

    # reneging (A5, A15) -------------------------------------------------------------------
    RENEGE_QUEUES = (
        ("booth_new", "permit", lambda c: c.cls == ROUTINE),
        ("counter_new", "licensing", lambda c: True),
        ("pay", "payments", lambda c: not c.is_referral),
    )

    def renege_sweep(self):
        for qname, loc, eligible in self.RENEGE_QUEUES:
            q = self.queues[qname]
            for req in list(q.items):
                c = req.cust
                if eligible(c) and self.now - c.qstart > c.patience:
                    q.remove(self.now, req)
                    if c.counted:
                        self.reneges[(loc, c.cls)] = self.reneges.get((loc, c.cls), 0) + 1
                    self.log(f"renege #{c.id} {CLASS_NAME[c.cls]} from {qname}")
                    self.leave(c)
        nxt = self.now + self.cfg.renege_interval
        if nxt < self.horizon:
            self.schedule_event(nxt, self.renege_sweep)

    # departure ----------------------------------------------------------------------------
    def balk(self, c, location):
        if c.counted:
            self.balks[(location, c.cls)] = self.balks.get((location, c.cls), 0) + 1
        if c.cls == EXPEDITED:
            self.weekly[c.week]["exp_den"] += 1         # A10: balk = missed standard
        self.log(f"balk #{c.id} {CLASS_NAME[c.cls]} at {location}")
        self.leave(c)

    def served(self, c):
        cls, tis = c.cls, self.now - c.arriv_time
        w = self.weekly[c.week]
        w["done"] += 1
        w["tis_sum"] += tis
        if cls == EXPEDITED:
            w["exp_den"] += 1
            w["exp_met"] += c.expedmet
        if c.counted:
            self.completions[cls] += 1
            t = self.tallies
            t["first_serv"][cls].append(c.first_serv - c.arriv_time)
            t["qtime"][cls].append(c.qtime)
            t["tis"][cls].append(tis)
            t["va_pct"][cls].append(100.0 * c.va_time / tis)
            if cls == EXPEDITED:
                self.exped_met += c.expedmet
            if c.referral_wait is not None:
                self.referral_waits.append(c.referral_wait)
        self.log(f"served #{c.id} {CLASS_NAME[cls]} tis={tis:.1f}")
        self.leave(c)

    def leave(self, c):
        self.n_active -= 1
        self.n_active_tw.set(self.now, self.n_active)
        self._check_empty()

    # run ----------------------------------------------------------------------------------
    def run(self) -> dict:
        n_days = int(self.horizon // DAY)
        for d in range(n_days):
            if self.daytype(d * DAY) is None:
                continue
            self.schedule_event(d * DAY + OPEN - 1e-6, self.day_open, d)
            self.schedule_event(d * DAY + SHIFT_CHANGE, self.shift_change, d)
            self.schedule_event(d * DAY + CLOSE, self.day_close, d)
        if self.warmup > 0:
            self.schedule_event(self.warmup, self.start_statistics)
        for cls in CLASSES:
            self.schedule_arrival(cls, 0.0)
        self.schedule_event(0.0, self.renege_sweep)

        while self._events:
            t, _, fn, args = heapq.heappop(self._events)
            if t > self.horizon:
                break
            self.now = t
            fn(*args)
        self.now = self.horizon
        return self.results()

    # results ------------------------------------------------------------------------------
    def results(self) -> dict:
        cfg, T = self.cfg, self.horizon
        n_weeks = cfg.weeks - cfg.warmup_weeks
        for r in self.res.values():
            r.busy_tw.set(T, r.busy)
            r.avail_tw.set(T, r.avail_tw.v)
        for q in self.queues.values():
            q.tw.set(T, len(q))
        self.n_active_tw.set(T, self.n_active)

        stat_days = [(d, ot) for d, ot in self.daily if d * DAY >= self.warmup]
        ot_min = sum(ot for _, ot in stat_days)
        ot_cost = sum(ot / 60.0 * sum(cfg.schedule[p][self.daytype(d * DAY)][1] * WAGE[p] for p in STAFF)
                      for d, ot in stat_days)
        out = {}

        # counts and percentages (per week, weeks 2-5)
        for c in CLASSES:
            n, arr = CLASS_NAME[c], self.arrivals[c]
            b = sum(v for (l, k), v in self.balks.items() if k == c)
            r = sum(v for (l, k), v in self.reneges.items() if k == c)
            out[f"arrivals_per_week_{n}"] = arr / n_weeks
            out[f"throughput_per_week_{n}"] = self.completions[c] / n_weeks
            out[f"balk_pct_{n}"] = 100.0 * b / arr if arr else np.nan
            out[f"renege_pct_{n}"] = 100.0 * r / arr if arr else np.nan
            out[f"_balks_{n}"], out[f"_reneges_{n}"] = b, r
        for loc in ("lobby", "permit", "licensing", "payments"):
            out[f"balks_per_week_{loc}"] = sum(v for (l, k), v in self.balks.items() if l == loc) / n_weeks
        for loc in ("permit", "licensing", "payments"):
            out[f"reneges_per_week_{loc}"] = sum(v for (l, k), v in self.reneges.items() if l == loc) / n_weeks
        out["weekly_throughput"] = sum(self.completions.values()) / n_weeks

        # observation-based statistics
        for key, by_cls in self.tallies.items():
            for c in CLASSES:
                v = by_cls[c]
                out[f"{key}_{CLASS_NAME[c]}"] = float(np.mean(v)) if v else np.nan
                if key in ("qtime", "tis"):
                    out[f"{key}_p95_{CLASS_NAME[c]}"] = float(np.percentile(v, 95)) if v else np.nan
        out["referral_wait_payments"] = float(np.mean(self.referral_waits)) if self.referral_waits else np.nan

        # expedited standard (A1, A10)
        den = self.completions[EXPEDITED] + out["_balks_expedited"]
        out["expedited_compliance_pct"] = 100.0 * self.exped_met / den if den else np.nan
        served_exp = self.completions[EXPEDITED]
        out["expedited_compliance_served_pct"] = 100.0 * self.exped_met / served_exp if served_exp else np.nan

        # time-persistent statistics (weeks 2-5, over staffed time)
        staffed_min = sum(r.avail_tw.area for r in [self.res["booth"]]) / max(cfg.equipment["booth"], 1)
        for name, r in self.res.items():
            out[f"util_{name}_pct"] = 100.0 * r.busy_tw.area / r.avail_tw.area if r.avail_tw.area else np.nan
        for name, q in self.queues.items():
            out[f"avg_nq_{name}"] = q.tw.area / staffed_min
            out[f"max_nq_{name}"] = q.tw.max
        out["avg_active_while_staffed"] = self.n_active_tw.area / staffed_min
        out["max_active_entities"] = self.max_active               # whole run, incl. warm-up
        out["overtime_hours_per_week"] = ot_min / 60.0 / n_weeks
        out["max_daily_overtime_min"] = max((ot for _, ot in stat_days), default=0.0)
        out["carryover_days"] = self.carryover_days

        # costs (per week)
        eq = equipment_costs(cfg)
        out["staff_cost_sched"] = scheduled_staff_cost(cfg.schedule)
        out["overtime_cost"] = ot_cost / n_weeks
        out["equip_operating_added"] = eq["operating_weekly"]
        out["weekly_operating_cost"] = out["staff_cost_sched"] + out["overtime_cost"] + out["equip_operating_added"]
        out["added_capital_annual"] = eq["capital_annual"]
        out["weekly_cost_incl_capital"] = out["weekly_operating_cost"] + eq["capital_annual"] / 52.0

        # warm-up check: week 1 vs weeks 2-5
        for label, weeks in (("wk1", [0]), ("wk2_5", range(cfg.warmup_weeks, cfg.weeks))):
            ws = [self.weekly[w] for w in weeks]
            done, den = sum(w["done"] for w in ws), sum(w["exp_den"] for w in ws)
            out[f"{label}_throughput_per_week"] = done / len(ws)
            out[f"{label}_mean_tis"] = sum(w["tis_sum"] for w in ws) / done if done else np.nan
            out[f"{label}_expedited_compliance_pct"] = 100.0 * sum(w["exp_met"] for w in ws) / den if den else np.nan

        self.verify(out)
        return {k: v for k, v in out.items() if not k.startswith("_")}

    def verify(self, out):
        """Built-in verification; any failure raises."""
        for c in CLASSES:
            n = CLASS_NAME[c]
            assert self.arrivals[c] == self.completions[c] + out[f"_balks_{n}"] + out[f"_reneges_{n}"], \
                f"conservation failed for {n}"
        assert self.n_active == 0, "customers still in the centre at the end of the run"
        assert out["_reneges_expedited"] == 0
        assert self.queues["checkin"].tw.max <= self.cfg.lobby_cap
        assert self.queues["booth_new"].tw.max <= self.cfg.permit_cap
        assert self.queues["counter_new"].tw.max <= self.cfg.licensing_cap
        for r in ("booth", "counter", "photo"):
            assert self.res[r].busy_tw.max <= self.res[r].cap


# ----------------------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------------------
def make(**kw) -> Config:
    cfg = Config()
    sched = kw.pop("schedule_changes", {})
    for pos, days in sched.items():
        for dt, shifts in days.items():
            cfg.schedule[pos][dt] = shifts
    for k, v in kw.items():
        if k == "equipment":
            cfg.equipment.update(v)
        else:
            setattr(cfg, k, v)
    return cfg


SCENARIOS = {
    # baseline and demand growth (Objective 4)
    "base": dict(),
    "growth": dict(demand_mult=1.1),
    # operating rules only, no new resources (Objective 3)
    "initial_first": dict(analyst_priority="initial_first"),
    "release_booth": dict(release_booth_on_referral=True),
    "release_booth_exp_first": dict(release_booth_on_referral=True, analyst_priority="expedited_first"),
    "reserve_1_booth": dict(reserve_booths_expedited=1),
    "analyst_4am_2pm": dict(schedule_changes={"analyst": {"wk": (4, 2), "sat": (4, 2)}}),
    # resources (Objectives 1, 2)
    "plus_analyst_wk": dict(schedule_changes={"analyst": {"wk": (4, 4)}}),
    "plus_booth": dict(equipment={"booth": 5}),
    "plus_booth_analyst": dict(equipment={"booth": 5}, schedule_changes={"analyst": {"wk": (4, 4), "sat": (4, 4)}}),
}


def run_replications(cfg: Config, reps: int, seed: int) -> pd.DataFrame:
    rows = []
    for rep in range(reps):
        out = ServiceCentreSim(cfg, seed, rep).run()
        out["rep"] = rep
        rows.append(out)
    return pd.DataFrame(rows)


def ci(x: pd.Series, level=0.95):
    x = x.dropna()
    n = len(x)
    if n < 2:
        return (x.mean() if n else np.nan), np.nan
    return x.mean(), stats.t.ppf(0.5 + level / 2, n - 1) * x.std(ddof=1) / math.sqrt(n)


KEY_OUTPUTS = [
    "expedited_compliance_pct", "first_serv_expedited", "first_serv_routine",
    "tis_routine", "tis_licensing", "tis_payments", "tis_p95_routine",
    "referral_wait_payments", "weekly_throughput",
    "balk_pct_routine", "renege_pct_routine", "renege_pct_licensing", "renege_pct_payments",
    "util_analyst_pct", "util_booth_pct", "util_clerk_pct", "util_officer_pct", "util_payclerk_pct",
    "overtime_hours_per_week", "weekly_operating_cost", "added_capital_annual", "max_active_entities",
]


def summarize(results: dict[str, pd.DataFrame], outputs=KEY_OUTPUTS):
    summary, diffs = {}, {}
    base = results.get("base")
    for name, df in results.items():
        summary[name] = {k: "{:.2f} ± {:.2f}".format(*ci(df[k])) for k in outputs}
        if base is not None and name != "base":
            diffs[name] = {k: "{:+.2f} ± {:.2f}".format(*ci(df[k] - base[k])) for k in outputs}
    return pd.DataFrame(summary), pd.DataFrame(diffs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--trace", type=int, default=0)
    ap.add_argument("--warmup-check", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 250, "display.max_columns", 30)

    if args.list:
        rows = {n: budget(make(**copy.deepcopy(kw))) for n, kw in SCENARIOS.items()}
        print(pd.DataFrame(rows).T.to_string())
        return
    if args.trace:
        ServiceCentreSim(Config(), args.seed, 0, trace_days=args.trace).run()
        return
    if args.warmup_check:
        df = run_replications(Config(), args.reps, args.seed)
        cols = ["throughput_per_week", "mean_tis", "expedited_compliance_pct"]
        tab = {c: {"week 1": "{:.2f} ± {:.2f}".format(*ci(df[f"wk1_{c}"])),
                   "weeks 2-5": "{:.2f} ± {:.2f}".format(*ci(df[f"wk2_5_{c}"])),
                   "difference": "{:+.2f} ± {:.2f}".format(*ci(df[f"wk1_{c}"] - df[f"wk2_5_{c}"]))}
               for c in cols}
        print(pd.DataFrame(tab).T.to_string())
        return

    chosen = args.scenarios or list(SCENARIOS)
    results = {}
    for name in chosen:
        cfg = make(**copy.deepcopy(SCENARIOS[name]))
        results[name] = run_replications(cfg, args.reps, args.seed)
        b = budget(cfg)
        print(f"finished {name:26s} added capital ${b['added_capital_annual']:,.0f}/yr, "
              f"added weekly ${b['added_weekly_sched']:,.0f}, within budget: {b['within_budget']}")
    summary, diffs = summarize(results)
    print("\nMean ± 95% half-width (weeks 2-5)")
    print(summary.to_string())
    if not diffs.empty:
        print("\nPaired difference vs base (scenario − base), common random numbers")
        print(diffs.to_string())
    if args.csv:
        pd.concat([df.assign(scenario=n) for n, df in results.items()]).to_csv(args.csv, index=False)
        print(f"\nper-replication results written to {args.csv}")


if __name__ == "__main__":
    main()