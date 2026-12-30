"""LeRobot's dataset visualizer, built once on this computer and started from then on.

It is the page of https://huggingface.co/spaces/lerobot/visualize_dataset (Apache 2.0), at a
fixed commit, with the changes in lerobot_viewer.patch: it reads the data from this program
instead of the Hub, makes one chart per part of the robot, and shows the recordings' names.

Building needs the internet (git, npm, Google Fonts), about two minutes and 1 GB for the time
being. Nothing is installed: Bun, which builds and runs it, is one file in the same folder.
To use it on a computer without the internet, copy the folder that `folder()` names there.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import os
import platform
import shutil
import signal
import socket
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPOSITORY = "https://github.com/huggingface/lerobot-dataset-visualizer"
COMMIT = "1b29030492644fcdcc50511ed9b2f2ac5981230b"  # 2026-12-07
PATCH = Path(__file__).with_name("lerobot_viewer.patch")
BUN = "1.4.5"
# platform.machine() -> npm's name for it, and the checksum npm gives for that version.
BUNS = {
    "x86_64": (
        "bun-linux-x64",
        "IWX9BELoGHAUtMonkeSaNaZwXzRk+oDw6Mk+HBFXd3KHYIBNBsIGRupMZPcgNoDbJpLu6gAJjIoIVPZtt1aJ1g==",
    ),
    "aarch64": (
        "bun-linux-aarch64",
        "4BXmsSKnjOrlGWqZV4x/oWa7AVoR+B6lCXddMzOAXBIm3t50eslg9wb66gmtW1AamEQ1l1CDvmmruysEhqOWMg==",
    ),
}
START_S = 30.0


class SiteError(RuntimeError):
    pass


def folder(cache: Path) -> Path:
    what = hashlib.sha256(f"{COMMIT} {BUN} {platform.machine()}".encode() + PATCH.read_bytes())
    return cache / f"site-{what.hexdigest()[:12]}"


def _run(command: list[str], where: Path, **env: str) -> None:
    program = subprocess.Popen(
        command,
        cwd=where,
        env=os.environ | env,
        text=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        said, _ = program.communicate()
    except BaseException:  # Ctrl+C: also ends what the command has started itself
        os.killpg(program.pid, signal.SIGKILL)
        program.wait()
        raise
    if program.returncode:
        last = "\n".join(said.strip().splitlines()[-15:])
        raise SiteError(f"{' '.join(command[:3])} failed:\n{last}")


def _bun(goal: Path) -> None:
    if platform.system() != "Linux" or platform.machine() not in BUNS:
        raise SiteError(f"no Bun for {platform.system()} on {platform.machine()} is set up here")
    name, checksum = BUNS[platform.machine()]
    url = f"https://registry.npmjs.org/@oven/{name}/-/{name}-{BUN}.tgz"
    try:
        with urllib.request.urlopen(url, timeout=120) as answer:
            data = answer.read()
    except OSError as e:
        raise SiteError(f"cannot download Bun from {url}: {e}") from e
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != checksum:
        raise SiteError(f"{url} is not the file it was when this was written; not used")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        program = archive.extractfile("package/bin/bun")
        assert program is not None
        goal.write_bytes(program.read())
    goal.chmod(0o755)


def build(cache: Path) -> Path:
    """The folder of the finished page. Does nothing when it is there already."""
    goal = folder(cache)
    if goal.is_dir():
        return goal
    if shutil.which("git") is None:
        raise SiteError("git is needed to fetch the page: sudo apt install git")
    cache.mkdir(parents=True, exist_ok=True)
    print("The first start prepares LeRobot's page. It takes about two minutes, only once.")
    with tempfile.TemporaryDirectory(dir=cache, prefix=".building-") as name:
        work = Path(name)
        source, bun = work / "source", work / "bun"
        source.mkdir()
        print("  1/4  Bun", flush=True)
        _bun(bun)
        print("  2/4  the page's source", flush=True)
        _run(["git", "init", "-q"], source)
        _run(["git", "fetch", "-q", "--depth", "1", REPOSITORY, COMMIT], source)
        _run(["git", "checkout", "-q", "FETCH_HEAD"], source)
        env = {
            "BUN_INSTALL_CACHE_DIR": str(work / "packages"),
            "NEXT_TELEMETRY_DISABLED": "1",
            # `next` asks for node; Bun stands in for it, so that none has to be installed.
            "PATH": f"{work}{os.pathsep}{os.environ['PATH']}",
        }
        print("  3/4  the packages it needs", flush=True)
        _run([str(bun), "install", "--frozen-lockfile", "--ignore-scripts"], source, **env)
        _run(["git", "apply", str(PATCH)], source)  # also changes one of those packages
        print("  4/4  building", flush=True)
        _run([str(bun), "--bun", "run", "build"], source, **env)
        ready = source / ".next" / "standalone"
        shutil.copytree(source / ".next" / "static", ready / ".next" / "static")
        shutil.copy2(source / "LICENSE", ready / "LICENSE")
        shutil.move(bun, ready / "bun")
        ready.rename(goal)
    for old in cache.glob("site-*"):
        if old != goal:
            shutil.rmtree(old, ignore_errors=True)
    return goal


class Site:
    """The page's own server, reachable from this computer only; server.py stands before it."""

    def __init__(self, where: Path) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            self.port: int = free.getsockname()[1]
        self._log = tempfile.TemporaryFile()  # noqa: SIM115
        self._program = subprocess.Popen(
            [str(where / "bun"), "--bun", "server.js"],
            cwd=where,
            env=os.environ
            | {
                "PORT": str(self.port),
                "HOSTNAME": "127.0.0.1",
                "NODE_ENV": "production",
                "NEXT_TELEMETRY_DISABLED": "1",
            },
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        until = time.monotonic() + START_S
        while not self._answers():
            if self._program.poll() is not None or time.monotonic() > until:
                self.close()
                self._log.seek(0)
                raise SiteError(f"the page did not start:\n{self._log.read()[-2000:].decode()}")
            time.sleep(0.1)

    def _answers(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1.0):
                return True
        except OSError:
            return False

    def ask(self, method: str, path: str, headers: dict[str, str]) -> tuple[int, dict, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30.0)
        try:
            connection.request(method, path, headers=headers)
            answer = connection.getresponse()
            return answer.status, dict(answer.getheaders()), answer.read()
        finally:
            connection.close()

    def close(self) -> None:
        if self._program.poll() is None:
            self._program.terminate()
            try:
                self._program.wait(5.0)
            except subprocess.TimeoutExpired:
                self._program.kill()
                self._program.wait()
