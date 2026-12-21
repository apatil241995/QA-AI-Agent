import asyncio
import os
from collections.abc import Mapping, Sequence
from pathlib import Path


class CommandTimeout(Exception):
    pass


async def run(
    args: Sequence[str | Path], *, cwd: Path, env: Mapping[str, str], seconds: float
) -> tuple[int, bytes, bytes]:
    """Run a program without a shell and with only the environment it is given."""
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        env={"PATH": os.environ.get("PATH", ""), "LANG": "en_US.UTF-8", **env},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(seconds):
            stdout, stderr = await process.communicate()
    except TimeoutError as error:
        raise CommandTimeout(f"{Path(args[0]).name} took longer than {seconds:.0f}s") from error
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode or 0, stdout, stderr
