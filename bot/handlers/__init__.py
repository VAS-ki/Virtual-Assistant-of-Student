from aiogram import Router

from bot.handlers import common, errors, fallback, materials, qa, quiz, shelf, summary, upload


def setup_routers() -> Router:
    root = Router(name="root")
    # Порядок важен: команды и кнопки меню — раньше, свободный текст — последним
    root.include_routers(
        errors.router,
        common.router,
        shelf.router,
        upload.router,
        materials.router,
        summary.router,
        quiz.router,
        qa.router,
        fallback.router,
    )
    return root
