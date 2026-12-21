#!/usr/bin/env bash
# Скачивание реальных корпусов диалогов с GitHub (без внешних зависимостей).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw

# DailyDialog (13 118 диалогов на бытовые темы, разметка речевых актов и эмоций)
curl -sL -o dailydialog.tar.gz https://codeload.github.com/WSHAPER/xdailydialog-ru/tar.gz/refs/heads/main
tar xzf dailydialog.tar.gz

# Cornell Movie-Dialogs (83 097 диалогов, ~300 тыс. реплик)
curl -sL -o cornell.tar.gz https://codeload.github.com/karma9874/Seq2Seq-Chatbot/tar.gz/refs/heads/master
tar xzf cornell.tar.gz --wildcards '*Datasets*'

echo "готово:"
ls
