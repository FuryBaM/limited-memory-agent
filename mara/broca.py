"""Only the public speech act and register are exposed to the renderer."""
from types import MappingProxyType

VOCAB = MappingProxyType({
    ('reply','neutral'): 'Я слушаю. Давай обсудим.',
    ('refuse','calm_firm'): 'Я не соглашусь на это.',
    ('probe','cold'): 'Уточни, пожалуйста, что ты предлагаешь.',
    ('unknown','neutral'): 'Пока не знаю.',
})


def render(intent, tone):
    return VOCAB[intent,tone]
