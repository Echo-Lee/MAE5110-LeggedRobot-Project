"""Sync Go2Osc to the Jetson and run its dedicated actor/estimator entry point."""

import argparse
from pathlib import Path
import shlex

from scripts.deploy_go2_remote import (
    TMUX_SESSION,
    pull_logs_command,
    remote_bundle_path,
    run,
    sync_commands,
)

DEPLOY_MODULE = "go2_deploy.custom_implementation.deploy_go2osc"
SERVICE_TEMPLATE = "go2_deploy/custom_implementation/go2osc_launcher.service"


def launch_command(host, remote_dir, bundle, interface, cyclonedds_home):
    deploy = (
        f"cd {shlex.quote(remote_dir)} && "
        'export PATH="$HOME/.local/bin:$PATH" && '
        f"export CYCLONEDDS_HOME={cyclonedds_home} && "
        f"uv run --frozen --no-dev --extra unitree_sdk python -m {DEPLOY_MODULE} "
        f"{shlex.quote(interface)} --bundle {shlex.quote(remote_bundle_path(bundle))}; "
        "exec bash --norc"
    )
    pane = f"bash --noprofile --norc -c {shlex.quote(deploy)}"
    tmux = f"tmux new-session -A -s {TMUX_SESSION} {shlex.quote(pane)}"
    return ["ssh", "-t", host, tmux]


def install_command(host, remote_dir, bundle, interface, cyclonedds_home):
    name = shlex.quote(Path(bundle).name)
    interface_replacement = shlex.quote(f"s|@INTERFACE@|{interface}|g")
    # Reuse the standard service name: only one RC listener should launch a
    # controller. The original install command can reinstall the standard one.
    unit = "/etc/systemd/system/go2_launcher.service"
    script = (
        f"cd {shlex.quote(remote_dir)} && "
        f'PATH="$HOME/.local/bin:$PATH" CYCLONEDDS_HOME={cyclonedds_home} '
        "uv sync --frozen --no-dev --extra unitree_sdk && "
        f"ln -sfn {name} logs/policies/current && "
        'sed -e "s|@USER@|$(id -un)|g" -e "s|@HOME@|$HOME|g" '
        '-e "s|@REPO@|$PWD|g" '
        f"-e {interface_replacement} {SERVICE_TEMPLATE} "
        f"| sudo tee {unit} >/dev/null && "
        "sudo systemctl daemon-reload && sudo systemctl enable go2_launcher && "
        "sudo systemctl restart go2_launcher && "
        f"echo 'Installed Go2Osc {name}: hold L1 + R1 to start it.'"
    )
    return ["ssh", "-t", host, f"bash --noprofile --norc -c {shlex.quote(script)}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="e.g. unitree@192.168.123.18")
    parser.add_argument("--bundle", help="Local Go2Osc bundle directory")
    parser.add_argument("--remote_dir", default="BigRedGym")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument(
        "--cyclonedds_home", default="$HOME/.local/opt/cyclonedds-0.10.2"
    )
    parser.add_argument("--pull_logs", action="store_true")
    parser.add_argument(
        "--install", action="store_true", help="Install RC startup service"
    )
    parser.add_argument("--dry_run", action="store_true", help="Print commands only")
    args = parser.parse_args()
    if args.pull_logs:
        run(pull_logs_command(args.host, args.remote_dir), args.dry_run)
        return
    if not args.bundle:
        parser.error("--bundle is required unless --pull_logs is given")
    if not (Path(args.bundle) / "deploy_meta.json").is_file():
        parser.error("--bundle must contain deploy_meta.json")
    if not (Path(args.bundle) / "estimator.pt").is_file():
        parser.error("--bundle must contain estimator.pt from export_go2osc")
    for command in sync_commands(args.host, args.remote_dir, args.bundle):
        run(command, args.dry_run)
    command = (install_command if args.install else launch_command)(
        args.host, args.remote_dir, args.bundle, args.interface, args.cyclonedds_home
    )
    run(command, args.dry_run)


if __name__ == "__main__":
    main()
