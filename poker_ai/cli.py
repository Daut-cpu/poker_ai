"""Command-line interface: ``poker-ai <command>`` (or ``python -m poker_ai``)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path


def _session(args):
    from .app.session import AssistantSession
    from .chat.llm import make_llm
    from .vision.profile import TableProfile
    prof = TableProfile.load(args.profile) if getattr(args, "profile", None) else None
    return AssistantSession(prof, llm=make_llm(getattr(args, "llm", False)))


def cmd_serve(args):
    import uvicorn
    from .server.app import create_app
    sess = _session(args)
    if args.llm and sess.chat.llm is None:
        print("! LLM не подключена: установите пакет anthropic и выполните `ant auth login` (или задайте ANTHROPIC_API_KEY)")
    print(f"Poker AI Assistant: http://{args.host}:{args.port}")
    uvicorn.run(create_app(sess), host=args.host, port=args.port, log_level="warning")


def cmd_analyze(args):
    from .chat import formatting as F
    from .core.cards import parse_cards
    from .poker_math.ranges import Range
    from .state.tracker import StateTracker
    from .strategy.engine import EngineOptions, StrategyEngine
    t = StateTracker(big_blind=args.bb, small_blind=args.bb / 2)
    s = t.set_manual(hero_cards=parse_cards(args.hero), board=parse_cards(args.board or ""), pot=args.pot,
                     to_call=args.to_call, hero_stack=args.stack, villain_stack=args.villain_stack or args.stack,
                     opponents=args.opponents, position=args.position, villain_position=args.villain_position)
    overrides = None
    if args.villain_range:
        overrides = {p.seat: Range.parse(args.villain_range) for p in s.opponents()}
    eng = StrategyEngine(options=EngineOptions(include_next_card=args.next_card))
    a = eng.analyze(s, overrides).as_dict()
    if args.json:
        print(json.dumps(a, ensure_ascii=False, indent=2, default=str))
    else:
        print(F.full_report(a))


def cmd_equity(args):
    from .core.cards import parse_cards
    from .poker_math.equity import calculate_equity
    from .poker_math.ranges import Range
    r = calculate_equity(parse_cards(args.hero), [Range.parse(v) for v in args.villain], parse_cards(args.board or ""),
                         parse_cards(args.dead or ""), iterations=args.iterations, time_limit=args.time)
    print(f"Equity {r.equity:.2%}  (win {r.win:.2%} / tie {r.tie:.2%} / lose {r.lose:.2%})  "
          f"{r.method}, {r.samples} samples, {r.elapsed * 1000:.0f} ms")


def cmd_select_region(args):
    from .capture.screen import select_region_interactive
    reg = select_region_interactive(args.monitor)
    if reg is None:
        print("Область не выбрана")
        return
    reg.save()
    print(f"Сохранено: {reg}")


def cmd_sim_profile(args):
    from .simulator.templates import build_simulator_profile
    build_simulator_profile(args.directory)
    print(f"Профиль симулятора создан: {args.directory}")


def cmd_new_profile(args):
    from .simulator.layout import default_profile
    p = default_profile()
    p.name = Path(args.directory).name
    path = p.save(args.directory)
    print(f"Создан шаблон профиля {path}. Отредактируйте координаты областей (доли 0..1 от захваченной области),\n"
          f"затем обучите шаблоны: poker-ai calibrate --profile {args.directory} --image screenshot.png --hero 'Ah Kd' --board '...'")


def cmd_calibrate(args):
    import cv2
    from .core.cards import parse_cards
    from .vision.cards import CardRecognizer
    from .vision.ocr import TemplateNumberReader
    from .vision.profile import TableProfile, crop
    prof = TableProfile.load(args.profile)
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Не удалось открыть {args.image}")
    rec = CardRecognizer(prof)
    n = 0
    for rect, card in zip(prof.hero_cards, parse_cards(args.hero or "")):
        n += rec.learn(img, rect, card)
    for rect, card in zip(prof.board, parse_cards(args.board or "")):
        n += rec.learn(img, rect, card)
    rec.save()
    digits = TemplateNumberReader.from_dir(prof.templates_dir / "digits", prof.text_light_on_dark)
    k = 0
    for spec in args.number or []:
        # seat3.stack=125.5  |  pot=40
        key, val = spec.split("=")
        if key == "pot":
            rect = prof.pot
        else:
            seat, field = key.split(".")
            rect = getattr(prof.seat(int(seat.replace("seat", ""))), field)
        if digits.learn(crop(img, rect), val):
            k += 1
        else:
            print(f"! не удалось сопоставить цифры для {spec}")
    digits.t.save(prof.templates_dir / "digits")
    print(f"Добавлено шаблонов карт: {n}, чисел: {k}. Шаблоны: {prof.templates_dir}")


def cmd_demo(args):
    """Play simulated hands through the full CV -> state -> strategy chain in the terminal."""
    from .chat import formatting as F
    from .simulator.renderer import render_table
    from .simulator.script import HandScript
    sess = _session(args)
    script = HandScript(seed=args.seed)
    for h in range(args.hands):
        for snap in script.hand():
            img = render_table(snap, (1280, 720), sess.profile)
            sess.process_frame(img)
            sess.process_frame(img)
        st = sess.tracker.state
        print(f"\n=== Раздача #{st.hand_number}: {st.as_dict()['hero_cards']['value']} | {st.as_dict()['board']['value']} ===")
        for a in st.actions:
            print(f"  {a.street.value:7s} seat {a.seat} {a.type.value:7s} {a.total_bet:g}")
    print("\n" + F.full_report(sess.analyze_now()))


def cmd_bench_vision(args):
    from .core.cards import card_str
    from .simulator.renderer import random_table, render_table
    from .vision.pipeline import VisionPipeline
    from .vision.profile import TableProfile
    from .app.session import DEFAULT_PROFILE
    prof = TableProfile.load(args.profile or DEFAULT_PROFILE)
    pipe = VisionPipeline(prof)
    rnd = random.Random(args.seed)
    ok = total = unsure = wrong = 0
    t0 = time.time()
    for i in range(args.frames):
        t = random_table(rnd)
        size = rnd.choice([(1280, 720), (1366, 768), (1600, 900), (1920, 1080)])
        img = render_table(t, size, prof, noise=rnd.choice([0, 4, 8]), jpeg_quality=rnd.choice([None, 85, 70]), seed=i)
        o = pipe.process(img)
        for want, rd in list(zip(t.hero_cards, o.hero_cards)) + list(zip(t.board, o.board)):
            total += 1
            if rd.card == want and rd.confidence >= 0.9:
                ok += 1
            elif rd.card is None or rd.confidence < 0.9:
                unsure += 1
            else:
                wrong += 1
                print("  ошибка:", card_str(want), "->", card_str(rd.card), rd.confidence)
    dt = (time.time() - t0) / args.frames
    print(f"Карт: {total}; верно и уверенно: {ok} ({ok / total:.2%}); неуверенно: {unsure}; ошибочно: {wrong}; "
          f"{dt * 1000:.0f} мс/кадр")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="poker-ai", description="Poker AI Assistant (NLHE): анализ раздачи по захвату экрана")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="запустить веб-интерфейс")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--profile", help="папка профиля стола (по умолчанию - симулятор)")
    s.add_argument("--llm", action="store_true", help="включить Claude для свободных вопросов в чате")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("analyze", help="анализ раздачи, введённой вручную")
    s.add_argument("--hero", required=True)
    s.add_argument("--board", default="")
    s.add_argument("--pot", type=float, required=True, help="банк без ставок текущей улицы")
    s.add_argument("--to-call", type=float, default=0.0)
    s.add_argument("--stack", type=float, default=100.0)
    s.add_argument("--villain-stack", type=float)
    s.add_argument("--opponents", type=int, default=1)
    s.add_argument("--position")
    s.add_argument("--villain-position")
    s.add_argument("--villain-range", help="диапазон соперника, напр. 'TT+, AQs+, AKo' или '15%%'")
    s.add_argument("--bb", type=float, default=1.0)
    s.add_argument("--next-card", action="store_true", help="разбивка Equity по следующей карте")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_analyze)

    s = sub.add_parser("equity", help="калькулятор Equity")
    s.add_argument("--hero", required=True)
    s.add_argument("--board", default="")
    s.add_argument("--villain", action="append", default=[], help="рука или диапазон соперника (можно несколько раз)")
    s.add_argument("--dead", default="")
    s.add_argument("--iterations", type=int, default=100_000)
    s.add_argument("--time", type=float, default=1.0)
    s.set_defaults(fn=lambda a: cmd_equity(a) if a.villain else (a.villain.append("random"), cmd_equity(a)))

    s = sub.add_parser("select-region", help="выделить область стола мышью и сохранить")
    s.add_argument("--monitor", type=int, default=1)
    s.set_defaults(fn=cmd_select_region)

    s = sub.add_parser("new-profile", help="создать шаблон профиля стола для своего клиента")
    s.add_argument("directory")
    s.set_defaults(fn=cmd_new_profile)

    s = sub.add_parser("calibrate", help="обучить шаблоны карт/цифр по размеченному скриншоту")
    s.add_argument("--profile", required=True)
    s.add_argument("--image", required=True)
    s.add_argument("--hero", default="")
    s.add_argument("--board", default="")
    s.add_argument("--number", action="append", help="известное число: pot=40 или seat2.stack=125")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("sim-profile", help="пересоздать профиль и шаблоны симулятора")
    s.add_argument("directory")
    s.set_defaults(fn=cmd_sim_profile)

    s = sub.add_parser("demo", help="прогнать симулированные раздачи через весь конвейер")
    s.add_argument("--hands", type=int, default=2)
    s.add_argument("--seed", type=int, default=3)
    s.add_argument("--profile")
    s.add_argument("--llm", action="store_true")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("bench-vision", help="точность распознавания карт на симуляторе")
    s.add_argument("--frames", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--profile")
    s.set_defaults(fn=cmd_bench_vision)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
