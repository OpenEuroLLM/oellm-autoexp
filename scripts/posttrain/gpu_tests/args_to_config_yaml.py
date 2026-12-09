#!/usr/bin/env python3
"""Write the Megatron arguments of a command line as the exporter's config yaml ({backend: {megatron: ...}},
what oellm_autoexp.hf_export.export_q35.megatron_args reads), via Megatron's own parser.

    python args_to_config_yaml.py <out.yaml> <megatron args...>
"""

import sys

import yaml


def main(path: str, argv: list[str]) -> None:
    from megatron.training.arguments import parse_args

    sys.argv = ["megatron", *argv]
    args = parse_args(ignore_unknown_args=True)
    plain = (bool, int, float, str)  # exact types: enums (e.g. exit signals) subclass int
    m = {}
    for k, v in vars(args).items():
        if type(v) in plain or v is None:
            m[k] = v
        elif isinstance(v, (list, tuple)) and all(type(x) in plain for x in v):
            m[k] = list(v)
    with open(path, "w") as f:
        yaml.safe_dump({"backend": {"megatron": m}}, f, sort_keys=True)
    print(f"wrote {len(m)} arguments to {path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
