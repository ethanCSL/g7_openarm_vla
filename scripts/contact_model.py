"""Make, tune and judge the fast contact model M_theta.
See `--help` and modules/g7_openarm_dynamics/README.md.

    uv run scripts/contact_model.py examine m_theta.pt --data trials/ --model contact_model/peg.toml
"""

from g7_openarm_dynamics.cli import main

if __name__ == "__main__":
    main()
