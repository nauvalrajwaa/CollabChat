"""The CollabChat folder in the user's Google Drive, and the note in it that explains it."""

from __future__ import annotations

from collabchat_backend.config import settings

DRIVE_ROOT = f"{settings.drive_mount_path.rstrip('/')}/MyDrive"
APP_FOLDER = f"{DRIVE_ROOT}/CollabChat"
ENGINES_FOLDER = f"{APP_FOLDER}/engines/llama.cpp"
# Where the first versions of the app kept engines.
OLD_ENGINES_FOLDER = f"{APP_FOLDER}/bin/llama-cpp"

GUIDE = """This folder belongs to CollabChat.

models/              Your models, one folder for each. Delete them in the app, under Models.
engines/llama.cpp/   The program that runs the models, renewed every two weeks.
gpu-code/T4/         Code that the T4 GPU has already prepared, so that a new VM starts faster.

You can delete engines and gpu-code at any time. CollabChat makes them again, and the next start
takes a few minutes longer. Chats and attachments are not stored here; they are on your Mac.
"""
