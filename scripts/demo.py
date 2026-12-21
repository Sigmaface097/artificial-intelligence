"""Демонстрация: фиксированный диалог через обученную модель.

Запуск: PYTHONPATH=src python3 scripts/demo.py
"""
import sys

sys.path.insert(0, "src")

from chatbot.dialog import Chat  # noqa: E402

SCRIPT = [
    "Hi! How are you?",
    "I would like to book a table for two, please.",
    "Do you have any coffee?",
    "How much does it cost?",
    "What time does the shop open?",
    "Thank you very much, goodbye.",
]


def main():
    chat = Chat("models", seed=42)
    print("Диалог с обученной моделью (корпус: DailyDialog + Cornell Movie-Dialogs)\n")
    for turn in SCRIPT:
        res = chat.respond(turn)
        print(f"ты>     {turn}")
        print(f"бот>    {res['text']}")
        print(f"        [{res['source']}, уверенность {res['confidence']}, акт {res['act']}]")
        print()
    print("Порождение новых реплик языковой моделью:")
    for _ in range(6):
        toks = chat.lm.generate(max_len=14, rng=chat.rng)
        from chatbot.tokenizer import detokenize
        print("   ", detokenize(toks))


if __name__ == "__main__":
    main()
