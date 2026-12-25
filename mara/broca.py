"""Read-only rendering from the speech act, register and graph explanation."""
from types import MappingProxyType
from .contracts import SelfReport

VOCAB = MappingProxyType({
    ('reply','neutral'): 'Я слушаю. Давай обсудим.',
    ('refuse','calm_firm'): 'Я не соглашусь на это.',
    ('probe','cold'): 'Уточни, пожалуйста, что ты предлагаешь.',
    ('unknown','neutral'): 'Пока не знаю.',
})


def render(intent, tone, reason_nodes, counterfactuals):
    if intent == 'reply':
        if 'domain=anomalies' in reason_nodes:
            return 'Давай сверим. Что ожидалось и что получилось?'
        if 'domain=structure' in reason_nodes:
            return 'Давай разложим всё по шагам. С чего начнём?'
        if 'domain=novelty' in reason_nodes:
            return 'Что мы уже знаем об этом сигнале? Давай проверим первую догадку.'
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


_TOPICS = MappingProxyType({
    'anomalies': 'искать сбои и противоречия',
    'structure': 'наводить порядок в данных',
    'novelty': 'исследовать незнакомые сигналы',
    'noise': 'разбираться в потоке шума',
})


def render_self_report(report: SelfReport) -> str:
    """Verbalize only the given immutable snapshot of shared weights."""
    lines = [_experience(report)]
    if report.negative_tokens:
        lines.append('Я чаще теряла силы после слов «' + '», «'.join(report.negative_tokens) + '».')
    if report.positive_tokens:
        lines.append('С полезным сдвигом у меня связаны слова «' + '», «'.join(report.positive_tokens) + '».')
    if not report.negative_tokens and not report.positive_tokens:
        lines.append('Устойчивых словесных связей у меня пока нет.')
    return ' '.join(lines)


def _experience(report):
    if report.encounters:
        return _render_signals(report)
    if not report.active_count:
        return 'Я пока присматриваюсь. Ещё ни на чём не остановилась.'
    lines = []
    seen = dict(anomalies='сбои', structure='разрозненные данные',
                novelty='незнакомые сигналы', noise='повторяющийся шум')
    if report.scores:
        lines.append('Мне встречались ' + ', '.join(seen[d] for d, _, _ in report.scores) + '.')
    if report.dominant_domains:
        focus = ' и '.join(_TOPICS[d] for d in report.dominant_domains)
        lines.append(f'Сейчас мне больше всего хочется {focus}.')
    else:
        lines.append('Я пока не выбрала главное занятие.')
    for domain in report.rejected_domains:
        lines.append(f'На {seen[domain]} я стараюсь тратить меньше сил.')
    capacity = 1000 - report.active_count
    lines.append(f'Для новых связей свободно {capacity - report.plastic_count} из {capacity} мест.')
    return ' '.join(lines)


def _describe(signal):
    a, b, c, d = signal
    change = {'low':'предсказуемые', 'mid':'умеренно необычные', 'high':'неожиданные'}[a]
    conflict = {'none':'без противоречий', 'mild':'с небольшими расхождениями',
                'sharp':'с резкими противоречиями'}[b]
    repeat = {'low':'редкими', 'mid':'периодическими', 'high':'частыми'}[c]
    stability = {'steady':'ровным', 'shifting':'переменчивым'}[d]
    return f'{change} сигналы {conflict}, с {repeat} повторами и {stability} откликом'


def _render_signals(report):
    lines = []
    if report.engaged_profile:
        lines.append(f'Чаще всего я вкладываю силы в {_describe(report.engaged_profile[0])}.')
    else:
        lines.append('Я пока присматриваюсь.')
    if report.dropped_profile:
        lines.append(f'Чтобы сберечь силы, я пропускаю {_describe(report.dropped_profile[0])}.')
    lines.append(f'Всего я пропустила {report.selectivity_ratio:.0%} сигналов. '
                 f'В среднем у меня оставалось {report.avg_energy:.0%} энергии.')
    return ' '.join(lines)
