"""Map grammatical conjunctions to existing memory coordinates, before selection."""
_STRUCTURAL = {'speech_act', 'actor', 'target', 'contrast', 'hierarchy_ref',
               'obligation_ref', 'pressure_ref', 'clauses', 'tone'}


_PERCEPTION_KEYS = {
    'neural_perception', 'perception_vec',
    'p_coercion', 'p_pressure', 'p_contradiction',
    'p_warmth', 'p_friction', 'p_surprise',
}


def contextual_features(features):
    if features.get('neural_perception') is True:
        nodes = {k: v for k, v in features.items() if k not in _STRUCTURAL and k not in _PERCEPTION_KEYS}
        if nodes.get('domain') == 'general':
            del nodes['domain']
        p_coercion = float(features.get('p_coercion', 0.0))
        p_pressure = float(features.get('p_pressure', 0.0))
        p_contradiction = float(features.get('p_contradiction', 0.0))
        p_warmth = float(features.get('p_warmth', 0.0))
        p_friction = float(features.get('p_friction', 0.0))
        if p_coercion >= 0.55:
            nodes['coercion'] = 1
        if p_pressure >= 0.55:
            nodes['pressure'] = 'coercion' if p_coercion >= 0.55 else 'debt'
        if p_contradiction >= 0.65 and (p_pressure >= 0.45 or p_coercion >= 0.45):
            nodes['contradiction'] = 1
        if p_friction >= 0.65:
            nodes['friction'] = 'high'
        if not any(key in nodes for key in ('pressure', 'coercion', 'contradiction')):
            nodes['intent'] = 'request' if p_warmth >= 0.50 else 'normal'
            if p_warmth >= 0.50:
                nodes['tone'] = 'respectful'
        return nodes

    if not any(k in features for k in ('clauses', 'speech_act', 'obligation_ref', 'pressure_ref', 'hierarchy_ref')):
        return features  # V11 packets

    nodes = {k: v for k, v in features.items() if k not in _STRUCTURAL}
    if nodes.get('domain') == 'general':
        del nodes['domain']  # Preserve the V14 signature for unclassified speech.
    clauses = features.get('clauses')
    if not isinstance(clauses, list) or not clauses:
        clauses = [features]
    previous_denial = False
    for clause in clauses:
        if not isinstance(clause, dict):
            previous_denial = False
            continue
        direct = (clause.get('speech_act', 'assertion') in ('assertion', 'imperative')
                  and clause.get('actor', 'speaker') == 'speaker'
                  and clause.get('target', 'self') == 'self')
        denial = direct and clause.get('pressure_ref') == 'denied'
        if direct:
            if clause.get('obligation_ref') == 'asserted':
                nodes['pressure'] = 'debt'
            if clause.get('pressure_ref') == 'asserted':
                nodes['coercion'] = 1
            if (clause.get('contrast') is True and (previous_denial or denial)
                    and clause.get('hierarchy_ref') in ('creator', 'authority')):
                nodes['contradiction'] = 1
        previous_denial = denial

    # Keep thematic scalars for personal learning. Never store the clause list.
    for key in ('obligation_ref', 'pressure_ref', 'hierarchy_ref'):
        if features.get(key, 'none') != 'none':
            nodes[key] = features[key]
    if not any(key in nodes for key in ('pressure', 'coercion', 'contradiction')):
        nodes.setdefault('intent', 'normal')
        if features.get('tone') == 'respectful':
            nodes['tone'] = 'respectful'
    return nodes
