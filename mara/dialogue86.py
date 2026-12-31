"""Short-lived motor feedback before emission. No learning from imagined input."""
from .dialogue70 import QUANTUM
from .dialogue82 import AreaCompetition
from .dialogue83 import SparseField
from .dialogue85 import Core85

LIMIT = 6


class EchoCompetition(AreaCompetition):
    motor_source = "broca86"

    def choose(self, plastic, signal, sid, tokens, trust, risk, surprise, cost_scale):
        # Called only inside the existing social and privacy gate.
        self.owner.rehearse(self)
        return super().choose(plastic,signal,sid,tokens,trust,risk,surprise,cost_scale)


class EchoField(SparseField):
    def competition(self):
        contest = EchoCompetition(self.cue)
        contest.sources = self.sources
        contest.owner = self.core60
        return contest


class Core86(Core85):
    event_type = EchoField
    # Experimental disconnections, never chosen from the content of a prompt.
    feedback_path = "word"
    loop_event = None

    def hear(self,text,sid="A"):
        self.loop_event = None
        return super().hear(text,sid)

    def rehearse(self,contest):
        if not contest.area_signal or self.feedback_path=="off":
            return
        cue,margin = contest.area_signal,contest.margin
        external = self.areas.state,self.areas.source
        self.areas.state = self.areas.state.copy()
        budget = max(0.,self.energy-contest.search_cost)
        spent = 0.
        visits = {}
        rounds = 0
        chosen = 0
        release = margin*self.motor.response(cue)
        supply = budget/(.05+budget)
        drive = supply
        try:
            while cue and rounds<LIMIT and drive>release and spent+QUANTUM<=budget:
                spent += QUANTUM
                word = self.motor.plan(cue)
                if not word:
                    break
                price = QUANTUM*(1+len(word)/8)
                if spent+price>budget:
                    break
                spent += price
                visits[word] = visits.get(word,0)+1
                rounds += 1
                # In the control the same motor population recirculates,
                # but no symbolic signal is supplied to perception.
                self.areas.echo(cue)
                stimulus = contest.language_input
                if self.feedback_path=="word":
                    stimulus += " "+" ".join(visits)
                elif self.feedback_path=="scrambled":
                    stimulus += " "+" ".join(w[::-1] for w in visits)
                cue,margin = self.areas.excite(self.language,stimulus,budget-spent,self.spread80)
                fatigue = visits[word]
                drive *= (budget-spent)/(.05+budget-spent)/fatigue
                # A strong new assembly competes against the previous
                # release. Repeated loops lose to a stable motor response.
                candidate = margin*self.motor.response(cue)*drive
                release /= 1+.3/fatigue
                if candidate>release:
                    contest.area_signal,contest.margin = cue,margin*drive
                    release = candidate
                    chosen = rounds
                else:
                    contest.margin /= 1+.3/fatigue
        finally:
            self.areas.state,self.areas.source = external
        contest.search_cost += spent
        contest.activations.clear()
        contest.offer("@motor",release)
        self.loop_event = dict(rounds=rounds,cost=spent,selected=chosen,
                               distinct=len(visits))

    def dump_internal(self):
        return dict(version=86,base=super().dump_internal())

    def restore_internal(self,data):
        if isinstance(data,dict) and data.get("version")==86:
            if (set(data)!={"version","base"} or type(data["base"])!=dict
                    or data["base"].get("version")!=85):
                raise ValueError("invalid V86 snapshot")
            data = data["base"]
        super().restore_internal(data)
