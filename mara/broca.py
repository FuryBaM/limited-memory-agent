"""Read-only rendering from the speech act, register and graph explanation."""
from types import MappingProxyType
from .contracts import SelfReport, SpeechPlan

VOCAB = MappingProxyType({
    ('reply','neutral'): 'Я слушаю. Давай обсудим.',
    ('refuse','calm_firm'): 'Я не соглашусь на это.',
    ('probe','cold'): 'Уточни, пожалуйста, что ты предлагаешь.',
    ('unknown','neutral'): 'Пока не знаю.',
})


_SHORT = {
    'engage': ('Слушаю.', 'Давай.', 'Что дальше?', 'Я здесь.', 'Я тут.', 'Угу.'),
    'pushback': ('Давай без этого.', 'Не надо.', 'Погоди.', 'На этом всё.', 'Лучше не так.', 'Давай иначе.'),
    'brush_off': ('Может, позже?', 'Потом.', 'Не сейчас.', 'Давай потом.', 'В другой раз.', 'Пропущу.'),
    'refuse': ('Нет.', 'Не буду.', 'Я против.', 'Без меня.', 'Не согласна.', 'Откажусь.'),
    'probe': ('Что именно?', 'Уточни.', 'Что предлагаешь?', 'О чём ты?', 'В смысле?', 'Подробнее?'),
    'unknown': ('Не знаю.', 'Без понятия.', 'Не уверена.', 'Пока неясно.', 'Не скажу.', 'Трудно сказать.'),
}

# Cores have no final punctuation. Rhythm and follow-up are separate choices.
_CORES = {
    'engage': ('давай обсудим', 'давай разберёмся', 'мне интересно', 'продолжай', 'рассказывай', 'давай по порядку'),
    'surprise': ('вот это неожиданно', 'погоди, я не ожидала', 'вот это да', 'такого я не ждала',
                 'тут я удивилась', 'это уже интересно'),
    'sharp': ('тут что-то не сходится', 'погоди, тут нестыковка', 'одно другому мешает',
              'тут явно разнобой', 'тут я запуталась', 'тут что-то не так'),
    'pushback': ('давай без этого', 'мне так не подходит', 'давай чуть спокойнее', 'не надо так',
                 'я бы на этом остановилась', 'лучше давай иначе'),
    'negative': ('мне это не очень приятно', 'давай всё же без этого', 'мне так не хочется общаться',
                 'давай на этом остановимся', 'давай чуть мягче', 'я бы сменила тон'),
    'brush_off': ('проехали', 'давай потом', 'я пас', 'в другой раз', 'пропустим', 'сменим тему'),
    'refuse': ('я на это не согласна', 'я откажусь', 'обойдёмся без этого',
               'я в этом не участвую', 'без меня', 'я так не буду'),
    'probe': ('уточни, что ты предлагаешь', 'скажи чуть подробнее', 'поясни, о чём речь',
              'давай по порядку', 'сначала объясни', 'я хочу уточнить'),
    'unknown': ('пока не знаю', 'я не уверена', 'тут я теряюсь', 'мне пока неясно',
                'не могу сказать', 'мне сложно ответить'),
}
_REASONS = {'pressure': 'не хочу решать под давлением', 'force': 'я хочу решить сама, без принуждения',
            'conflict': 'тут противоречие'}
_QUESTIONS = {'engage': 'Что дальше?', 'sharp': 'Где мы разошлись?', 'surprise': 'Как так вышло?',
              'pushback': 'Договорились?', 'negative': 'Можем по-другому?',
              'refuse': 'Есть другой вариант?', 'probe': 'С чего начнём?', 'unknown': 'Есть детали?'}


def _register(plan):
    if plan.action == 'engage':
        if plan.contradiction == 'sharp':
            return 'sharp'
        if plan.surprise_band == 'high':
            return 'surprise'
    if plan.action == 'pushback' and plan.assoc_band == 'negative':
        return 'negative'
    return plan.action


def _start(opener, body):
    if opener == 'dry':
        return body[0].upper() + body[1:]
    return opener.capitalize() + ', ' + body


def render(plan: SpeechPlan) -> str:
    """Pure realization. Six distinct cores outnumber the five remembered lines."""
    if plan.action == 'initiate':
        starts = ('продолжим', 'ты ещё здесь', 'вернёмся к разговору',
                  'есть минутка', 'как там дела', 'можно тебя спросить')
        if plan.salient_token and '«' not in ''.join(plan.recent_replies[-2:]):
            return _start(plan.opener, f'помнишь про «{plan.salient_token}»? Как там дела?')
        for i in range(len(starts)):
            body = starts[(plan.variant+i) % len(starts)]
            line = _start(plan.opener, body + '?')
            if line not in plan.recent_replies:
                return line
    low = plan.energy_band == 'low'
    kind = _register(plan)
    choices = _SHORT[plan.action] if low else _CORES[kind]
    word = plan.salient_token
    echo = (word and word.isalpha() and 3 <= len(word) <= 32
            and not any('«' in line for line in plan.recent_replies[-2:])
            and (plan.assoc_band == 'negative' or plan.variant % 3 == 0))
    for offset in range(len(choices)):
        core = choices[(plan.variant + offset) % len(choices)]
        if low:
            text = core
        else:
            body = core
            if echo:
                lead = 'ты про' if plan.action == 'engage' else 'про'
                body = f'{lead} «{word}»? {core.capitalize()}'
            text = _start(plan.opener, body)
            text += '…' if plan.rhythm == 'pause' else '.'
            if plan.reason in _REASONS:
                text += ' ' + _REASONS[plan.reason].capitalize() + '.'
            if plan.rhythm == 'question':
                if kind == 'brush_off':
                    text = text[:-1] + ', а?'
                else:
                    text += ' ' + _QUESTIONS[kind]
        if text not in plan.recent_replies:
            return text
    return text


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
        lines.append(f'Больше всего меня цепляют {_describe(report.engaged_profile[0])}.')
    else:
        lines.append('Я пока присматриваюсь.')
    if report.dropped_profile:
        lines.append(f'А мимо меня чаще проходят {_describe(report.dropped_profile[0])}.')
    lines.append(f'В итоге я пропустила {report.selectivity_ratio:.0%} сигналов. '
                 f'В среднем у меня оставалось {report.avg_energy:.0%} энергии.')
    return ' '.join(lines)
