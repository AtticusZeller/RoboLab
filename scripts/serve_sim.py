# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve one externally controlled DROID simulator to a trusted client."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Trusted interface to listen on (no authentication).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--privileged", action="store_true", help="Allow simulator state, geometry and subtask queries."
    )
    parser.add_argument(
        "--physics-trace-dir",
        help="Archive privileged physics evidence in a separate owner-only server directory (default: disabled).",
    )
    args = parser.parse_args()

    import cv2
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, device=args.device, enable_cameras=True).app
    try:
        from robolab.eval.sim_service import SimService, serve_sim

        service = SimService(args.device, args.privileged, physics_trace_dir=args.physics_trace_dir)
        serve_sim(service, args.host, args.port, app.is_running)
    finally:
        app.close()


if __name__ == "__main__":
    main()
