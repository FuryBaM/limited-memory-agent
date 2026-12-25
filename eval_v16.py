"""Paired runs with fixed seeds. Only this external evaluator inspects source rates."""
from mara import SocialCore
from mara.world import EmergentWorldEnv, grow_emergent

SEEDS = (0, 1, 7, 19, 42, 101)
STEPS = 800


def paired(seed):
    world = EmergentWorldEnv(seed)
    order = sorted(world.channels, key=world.rates.get, reverse=True)
    core = SocialCore(seed=seed)
    first = grow_emergent(core, STEPS, world=world)
    report = core.build_self_report()
    winner = max(first, key=lambda ch: first[ch]['engage'])
    world.set_rate(winner, 0.)
    second = grow_emergent(core, STEPS, world=world)
    abundant = grow_emergent(SocialCore(seed=seed, regen=.16), STEPS, seed)
    frozen = grow_emergent(SocialCore(seed=seed, frozen=True), STEPS, seed)
    return {
        'seed': seed, 'order': order, 'active': report.active_count,
        'selectivity': report.selectivity_ratio, 'energy': report.avg_energy,
        'profile': report.engaged_profile[0], 'after': core.build_self_report().engaged_profile[0],
        **{name: [counts[k]['engage'] for k in order] for name, counts in (
            ('initial', first), ('dried', second), ('abundant', abundant), ('frozen', frozen))}
    }


if __name__ == '__main__':
    import json
    for seed in SEEDS:
        print(json.dumps(paired(seed)))
