import asyncio

from alembic import context

from app.config import get_settings
from app.db import create_engine
from app.models import Base, UTCDateTime


def render_item(kind, item, _autogen_context):
    # Keep migrations independent of the application code.
    if kind == "type" and isinstance(item, UTCDateTime):
        return "sa.DateTime(timezone=True)"
    return False


def run(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        render_as_batch=True,
        render_item=render_item,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_from_command_line() -> None:
    engine = create_engine(get_settings().resolved_database_url)
    async with engine.begin() as connection:
        await connection.run_sync(run)
    await engine.dispose()


if (connection := context.config.attributes.get("connection")) is not None:
    run(connection)
else:
    asyncio.run(run_from_command_line())
