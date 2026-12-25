"""Quantization shared by the input side and the sparse policy."""
AXES = ('surprise_band', 'contradiction', 'repetition', 'volatility')
BANDS = ('low', 'mid', 'high')
VALUES = (BANDS, ('none', 'mild', 'sharp'), BANDS, ('steady', 'shifting'))


def read_signal(features):
    if not all(k in features for k in AXES):
        return None
    signal = tuple(features[k] for k in AXES)
    if not all(x in choices for x, choices in zip(signal, VALUES)):
        raise ValueError('invalid signal')
    return signal


def band(value):
    return BANDS[min(int(value*3), 2)]


def projections(signal, energy, trust):
    # Signal and coarse resource-sensitive projections. Wider coordinates
    # transfer evidence between related observations.
    a, b, c, d = signal
    e, t = band(energy), band(trust)
    return (
        (signal, .38),
        ((*signal, e, t), .12),
        ((a, b, '*', '*'), .1),
        (('*', b, '*', d), .14),
        ((a, '*', c, '*'), .1),
        (('*', '*', c, d), .16),
    )


def valid_context(row):
    if len(row) not in (4, 6):
        return False
    if len(row) == 6 and any(x not in BANDS for x in row[4:]):
        return False
    filled = tuple(choices[0] if x == '*' else x for x, choices in zip(row, VALUES))
    return (all(x in choices for x, choices in zip(filled, VALUES))
            and tuple(row[:4]) in {key[:4] for key, _ in projections(filled, 1., 1.)}
            and (len(row) == 4 or '*' not in row))


class ChannelState(dict):
    """Observable simulator state. A transition records a successful world step.

    Plain feature dictionaries, including the same four bands in a text
    request, carry no such guarantee.
    """
