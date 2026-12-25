"""Diagnostic narration for the CLI, independent of dialogue generation."""
from types import MappingProxyType
from .contracts import SelfReport

def _start(opener, body):
    if opener == 'dry':
        return body[0].upper() + body[1:]
    return opener.capitalize() + ', ' + body


_TOPICS = MappingProxyType({
    'anomalies': 'искать сбои и противоречия',
    'structure': 'наводить порядок в данных',
    'novelty': 'исследовать незнакомые сигналы',
    'noise': 'разбираться в потоке шума',
})


def render_self_report(report: SelfReport) -> str:
    """Verbalize only the given immutable snapshot of shared weights."""
    story = _experience(report)
    lines = [_start(report.dominant_habit, story[0].lower() + story[1:])]
    if report.negative_tokens:
        words = '», «'.join(report.negative_tokens)
        lines.append(f'Когда слышу «{words}», обычно зря трачу силы.')
    if report.positive_tokens:
        words = '», «'.join(report.positive_tokens)
        lines.append(f'А когда слышу «{words}», дело обычно идёт.')
    if not report.negative_tokens and not report.positive_tokens:
        lines.append('Слов, которые я уверенно связываю с результатом, пока нет.')
    return ' '.join(lines)


def _experience(report):
    if report.encounters or report.engaged_profile or report.dropped_profile:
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
    capacity = report.plastic_limit - report.active_count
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
        lines.append(f'Больше всего меня цепляют {_describe(report.engaged_profile[0])}.')
    else:
        lines.append('Я пока присматриваюсь.')
    if report.dropped_profile:
        lines.append(f'А мимо меня чаще проходят {_describe(report.dropped_profile[0])}.')
    lines.append(f'В итоге я пропустила {report.selectivity_ratio:.0%} сигналов. '
                 f'В среднем у меня оставалось {report.avg_energy:.0%} энергии.')
    return ' '.join(lines)
