"""V15 key space and reporting, isolated from signal learning."""
from .contracts import DOMAINS, SelfReport


def domain_key(name):
    from .field import digest
    return digest('domain', name)


def shared_key(name):
    return domain_key(name) if name in DOMAINS else None


def report(field):
    """Only shared domain coordinates are attributable across identities."""
    def strength(key, actions):
        return sum(p.heat * max(0., p.weight) for action in actions
                   if (p := field.active.get((key, action))) is not None)

    scores, rejected = [], []
    for domain in DOMAINS:
        key = domain_key(domain)
        work = strength(key, ('engage', 'refuse'))
        skip = strength(key, ('brush_off', 'silence'))
        engage = field._get((key, 'engage'))
        if work or skip or engage:
            scores.append((domain, work, skip))
        if skip > work or (not work and engage and engage.weight < 0):
            rejected.append(domain)
    best = max((work for _, work, skip in scores if work > skip), default=0.)
    dominant = tuple(d for d, work, skip in scores if work == best and work > skip)
    return SelfReport(dominant, tuple(rejected), len(field.active), len(field.plastic),
                      field.pruned, tuple(scores))


def is_world_id(sid):
    return sid.startswith('world/') and sid[6:] in DOMAINS
