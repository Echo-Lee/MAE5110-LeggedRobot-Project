"""Export one Go2Osc checkpoint's actor and estimator for robot deployment."""

import argparse
from pathlib import Path

from go2_deploy.custom_implementation.go2osc_bundle import export_go2osc_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run_name", help="Run directory below logs/go2osc_push_glide_deploy"
    )
    source.add_argument(
        "--checkpoint_path", type=Path, help="Explicit model_<iteration>.pt"
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=-1,
        help="Iteration with --run_name; -1 selects the highest number",
    )
    parser.add_argument("--name", required=True, help="Output bundle name")
    parser.add_argument("--out_root", type=Path, default=Path("logs/policies"))
    args = parser.parse_args()
    if args.checkpoint_path is not None:
        if args.checkpoint != -1:
            parser.error("Use --checkpoint only with --run_name")
        checkpoint = args.checkpoint_path
    else:
        from go2_deploy.rl_controller import resolve_run_dir
        from gym.utils.helpers import select_model

        run_dir = resolve_run_dir("go2osc_push_glide_deploy", args.run_name)
        checkpoint = run_dir / select_model(str(run_dir), args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single directory name")
    metadata = export_go2osc_bundle(checkpoint, args.out_root / args.name)
    print(f"Wrote {metadata} (actor and estimator from {checkpoint})")


if __name__ == "__main__":
    main()
