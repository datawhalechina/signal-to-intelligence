"""Container defaults stay local, authenticated and independent of API credentials."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("filename,service,port", [
    ("docker-compose.yml", "jupyter", 8888),
    ("docker-compose.gpu.yml", "jupyter-gpu", 8889),
])
def test_compose_defaults_resolve_without_env_or_daemon(filename, service, port):
    if not shutil.which("docker"):
        pytest.skip("Optional Docker CLI is not installed")
    version = subprocess.run(["docker", "compose", "version"], capture_output=True, text=True)
    if version.returncode:
        pytest.skip("Optional Compose plugin is not installed")
    env = {key: value for key, value in os.environ.items() if not key.startswith("STI_")}
    result = subprocess.run(
        ["docker", "compose", "--env-file", os.devnull, "-f",
         str(ROOT / "deploy" / filename), "config", "--format", "json"],
        env=env, capture_output=True, text=True, check=True,
    )
    config = json.loads(result.stdout)
    target = config["services"][service]
    assert target["user"] == "1000:1000"
    assert target["working_dir"] == "/workspace"
    assert "env_file" not in target
    assert not any("API_KEY" in key for key in target.get("environment", {}))
    assert target["ports"][0]["host_ip"] == "127.0.0.1"
    assert int(target["ports"][0]["published"]) == port
    assert not target.get("command"), "Compose must use the authenticated Jupyter image command"
    assert target["volumes"][0]["source"] == str(ROOT)
    assert target["volumes"][0]["target"] == "/workspace"
    assert target["build"]["context"] == str(ROOT)


def test_image_and_build_context_do_not_disable_auth_or_include_secrets():
    dockerfile = (ROOT / "deploy/Dockerfile").read_text()
    assert dockerfile.rstrip().split("USER ")[-1].startswith("1000:1000")
    assert "--allow-root" not in dockerfile
    assert "token=''" not in dockerfile and "password=''" not in dockerfile
    assert "COPY . " not in dockerfile
    assert "fonts-noto-cjk" in dockerfile
    assert "jupyterlab>=4,<5" in dockerfile
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert "**" in ignore
    assert "!deploy/Dockerfile" in ignore
    for directory in (".env", "data/", "models/", ".git/", "node_modules/"):
        assert not any(line.startswith("!" + directory) for line in ignore)


def test_make_commands_and_docs_share_ports_and_lifecycle():
    makefile = (ROOT / "Makefile").read_text()
    assert "docker-check:" in makefile
    assert "docker-logs-gpu:" in makefile
    assert "up -d --build" in makefile
    block = makefile.split("docker-down:\n", 1)[1].split("docker-logs:", 1)[0]
    assert "|| true" not in block
    assert "--volumes" not in block and "--rmi" not in block
    readme = (ROOT / "deploy/README.md").read_text()
    assert "默认不需要 `.env`" in readme
    assert "127.0.0.1:8888" in readme and "127.0.0.1:8889" in readme
    assert "不要公开日志或登录链接" in readme
