"""Map grammatical conjunctions to existing memory coordinates, before selection."""
_STRUCTURAL = {'speech_act', 'actor', 'target', 'contrast', 'hierarchy_ref',
               'obligation_ref', 'pressure_ref', 'clauses', 'tone'}


def contextual_features(features):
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
