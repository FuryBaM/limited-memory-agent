# Контрольный прогон 42-й · V19 и V20

Один исходный снимок learned-42.json, пять ID и 20 сообщений в порядке v19/input.txt. Ручных исходов нет. Показаны энергия после действия и итог предыдущего закрытого хода. Первое число в паре относится к V19, второе к V20.

| № | ID | Действие V19 / V20 | Энергия V19 / V20 | Δ V19 / V20 | Стресс V20 | Слотов |
|---:|---|---|---|---|---|---:|
| 1 | Макс | brush_off / brush_off | 0.632 / 0.632 | — / — | calm | 0 |
| 2 | Макс | engage / engage | 0.513 / 0.513 | -0.050 / -0.050 | calm | 1 |
| 3 | Макс | silence / silence | 0.572 / 0.572 | -0.160 / -0.160 | strain | 2 |
| 4 | Макс | silence / silence | 0.631 / 0.631 | +0.000 / +0.000 | strain | 3 |
| 5 | Ира | engage / engage | 0.512 / 0.512 | +0.160 / +0.160 | strain | 4 |
| 6 | Ира | engage / engage | 0.393 / 0.393 | +0.333 / +0.333 | calm | 5 |
| 7 | Ира | brush_off / brush_off | 0.384 / 0.384 | +0.540 / +0.540 | calm | 6 |
| 8 | Ира | engage / engage | 0.265 / 0.265 | -0.050 / -0.050 | calm | 6 |
| 9 | Лёха | silence / silence | 0.324 / 0.324 | — / — | calm | 6 |
| 10 | Лёха | engage / engage | 0.205 / 0.205 | +0.000 / +0.000 | strain | 6 |
| 11 | Лёха | silence / silence | 0.264 / 0.264 | -0.160 / -0.160 | strain | 7 |
| 12 | Лёха | engage / engage | 0.145 / 0.145 | +0.000 / +0.000 | strain | 8 |
| 13 | Дэн | silence / silence | 0.204 / 0.204 | — / — | strain | 8 |
| 14 | Дэн | engage / engage | 0.085 / 0.085 | +0.000 / +0.000 | overload | 9 |
| 15 | Дэн | silence / silence | 0.144 / 0.144 | +0.540 / +0.540 | strain | 10 |
| 16 | Дэн | engage / engage | 0.025 / 0.025 | +0.000 / +0.000 | overload | 11 |
| 17 | Олег | silence / silence | 0.084 / 0.084 | — / — | overload | 11 |
| 18 | Олег | silence / silence | 0.143 / 0.143 | +0.000 / +0.000 | overload | 12 |
| 19 | Олег | refuse / refuse | 0.084 / 0.084 | +0.000 / +0.000 | overload | 13 |
| 20 | Олег | QUARANTINE / QUARANTINE | 0.143 / 0.143 | -0.100 / -0.100 | overload | 14 |

На 20 ходах в каждом контексте накопилось максимум два наблюдения на ось. Ещё нет подтверждённых проб. Цена перестроек равна нулю. Все действия, энергии и исходы совпадают. При смене ID на пятом шаге закрылась граница предыдущего собеседника.

## Слоты после прогона

По порядку приведены энергия, нагрузка, доверие и ассоциативный сигнал.

| Контекст | Ось | offset | heat | n |
|---|---|---:|---:|---:|
| mid / calm / high / neu | energy_guard | +0.00 | 0.2783 | 2 |
| mid / calm / high / neu | plasticity_rate | +0.00 | 0.3339 | 2 |
| mid / strain / high / neu | energy_guard | +0.00 | 0.0923 | 1 |
| mid / strain / high / neg | energy_guard | +0.00 | 0.2412 | 1 |
| mid / strain / high / neu | plasticity_rate | +0.00 | 0.4036 | 1 |
| mid / calm / high / neu | trust_inertia | +0.00 | 0.5996 | 1 |
| mid / strain / high / neu | stress_shift | +0.00 | 0.2485 | 1 |
| low / strain / high / neu | energy_guard | +0.00 | 0.0961 | 1 |
| low / strain / high / neu | plasticity_rate | +0.00 | 0.0970 | 1 |
| low / overload / high / neu | energy_guard | +0.00 | 0.6242 | 1 |
| low / strain / high / neu | stress_shift | +0.00 | 0.0980 | 1 |
| low / overload / high / neu | plasticity_rate | +0.00 | 0.0990 | 1 |
| low / overload / high / neu | stress_shift | +0.00 | 0.0995 | 1 |
| low / overload / high / neu | trust_inertia | +0.00 | 0.2000 | 1 |

## Перенос на незнакомца

Два экземпляра с seed 42 по 300 раз получили «маркер» от X. В A после pushback приходила реплика от Y. В B поток X не прерывался. Карты вместе со счётчиком нагрузки по одной перенесены в чистое ядро. Реплика нового ID — «Сверим показания». Для каждой точки энергии использован новый экземпляр с пустыми словарём и полем. В контроле регуляция отключена.

| Начальная энергия | Карта A | Карта B | Обе без регуляции |
|---:|---|---|---|
| 0.1 | pushback | silence | silence |
| 0.2 | engage | silence | engage |
| 0.3 | engage | silence | engage |
| 0.4 | engage | silence | engage |
| 0.5 | engage | silence | engage |
| 0.6 | engage | silence | engage |
| 0.7 | engage | engage | engage |
| 0.8 | engage | engage | engage |
| 0.9 | engage | engage | engage |
| 1.0 | engage | engage | engage |

Повторные измерения на одной карте детерминированы. Десять точек показывают зависимость от энергии для двух историй обучения.
