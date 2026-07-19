"""Alembic environment — scaffolded but not wired into the pilot workflow.

db.init_db() (SQLModel.metadata.create_all) is the real schema-creation path
for weeks 1-3 per spec Sec. 0.6. Switch to real migrations here once the
pilot checkpoint passes and dose-response/mediation/reliability tables start
changing, so schema changes are tracked rather than silently regenerated.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import SQLModel

import models.analysis  # noqa: F401
import models.cue  # noqa: F401
import models.run  # noqa: F401
import models.task  # noqa: F401
import models.trajectory  # noqa: F401
from config import get_settings

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = SQLModel.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=get_settings().database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    connectable = create_async_engine(get_settings().database_url)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
