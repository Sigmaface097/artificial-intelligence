"""Консольный чат. Запуск: PYTHONPATH=src python3 -m chatbot.cli [--debug]"""
import argparse
import os

from .dialog import Chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(os.path.join(args.models, "lm.pkl")):
        raise SystemExit("Модели не найдены. Сначала обучи: PYTHONPATH=src python3 -m chatbot.train")

    chat = Chat(args.models, seed=args.seed)
    print("Чат готов. Команды: /debug, /reset, /exit")
    while True:
        try:
            text = input("ты> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/reset":
            chat.reset()
            print("история очищена")
            continue
        if text == "/debug":
            args.debug = not args.debug
            print("debug:", args.debug)
            continue
        res = chat.respond(text, debug=args.debug)
        print(f"бот> {res['text']}   [{res['source']}, уверенность {res['confidence']}, акт {res['act']}]")
        if args.debug and "features" in res:
            print("     признаки:", res["features"])
            for alt in res["alternatives"]:
                print(f"     альтернатива: {alt['text']}  ({alt['score']}, {alt['source']})")


if __name__ == "__main__":
    main()
