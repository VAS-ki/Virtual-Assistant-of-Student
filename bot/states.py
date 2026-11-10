"""Состояния FSM (сценарии диалога)."""
from aiogram.fsm.state import State, StatesGroup


class UploadStates(StatesGroup):
    waiting_file = State()


class AskStates(StatesGroup):
    waiting_question = State()


class QuizStates(StatesGroup):
    answering = State()
