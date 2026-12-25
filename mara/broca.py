"""Read-only rendering from the speech act, register and graph explanation."""
from types import MappingProxyType

VOCAB = MappingProxyType({
    ('reply','neutral'): 'Я слушаю. Давай обсудим.',
    ('refuse','calm_firm'): 'Я не соглашусь на это.',
    ('probe','cold'): 'Уточни, пожалуйста, что ты предлагаешь.',
    ('unknown','neutral'): 'Пока не знаю.',
})


def render(intent, tone, reason_nodes, counterfactuals):
    if (intent, tone) == ('pushback', 'snappy'):
        return 'Хватит. Закроем тему.'
    if (intent, tone) == ('brush_off', 'dismissive'):
        return 'Давай о другом.'
    if intent == 'refuse':
        if 'contradiction=1' in reason_nodes:
            return 'Я не соглашусь. В предложении есть противоречие.'
        if any(n in ('coercion=1', 'pressure=coercion', 'intent=coercion') for n in reason_nodes):
            return 'Я не соглашусь действовать по принуждению.'
        if any(n.startswith('pressure=') or n == 'intent=pressure' for n in reason_nodes):
            return 'Я не соглашусь под давлением. Сформулируй просьбу без него.'
        if 'lower_predicted_harm' in counterfactuals:
            return 'Я откажусь. Вижу риск вреда.'
    if intent == 'probe' and 'cold' in reason_nodes:
        return 'Я пока осторожна. Можем продолжить спокойно, без давления?'
    return VOCAB[intent, tone]
