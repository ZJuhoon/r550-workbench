#!/usr/bin/env python3
"""Install the exact /robocup/ nginx location without touching the main SPA."""

from __future__ import annotations

from pathlib import Path
import time


CONFIG = Path("/etc/nginx/sites-enabled/resona")
BEGIN = "    # R550 ROBOCUP BEGIN\n"
END = "    # R550 ROBOCUP END\n"
BLOCK = BEGIN + """\
    location = /robocup { return 301 /robocup/; }
    location ^~ /robocup/ {
        proxy_pass http://127.0.0.1:8091/;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 60s;
        proxy_send_timeout 60s;
    }
""" + END


def main() -> int:
    text = CONFIG.read_text(encoding="utf-8")
    if BEGIN in text:
        print("NGINX_BLOCK_ALREADY_PRESENT")
        return 0
    marker = "    client_max_body_size 600m;\n"
    if marker not in text:
        raise SystemExit("nginx marker missing")
    backup = CONFIG.with_name(
        CONFIG.name + ".bak_robocup_" + time.strftime("%Y%m%d_%H%M%S")
    )
    backup.write_bytes(CONFIG.read_bytes())
    temporary = CONFIG.with_name(CONFIG.name + ".tmp")
    temporary.write_text(text.replace(marker, marker + BLOCK, 1), encoding="utf-8")
    temporary.replace(CONFIG)
    print("BACKUP", backup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
