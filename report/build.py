"""Turn rapport.html into a PDF with Chrome (or Edge).

    python report/build.py      # writes report/VeriClaim-Neural-Nexus.pdf

The team's names and emails come from report/equipe.local.json, which is never committed:
    [{"nom": "...", "email": "...", "role": "..."}]
"""

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TEAM = HERE / "equipe.local.json"
OUT = HERE / "VeriClaim-Neural-Nexus.pdf"
BROWSERS = ["chrome", "google-chrome", "chromium", "msedge", r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]


def team_table() -> str:
    if TEAM.is_file():
        members = json.loads(TEAM.read_text(encoding="utf-8"))
    else:
        print(f"No {TEAM.name}: the team table is left to fill in.")
        members = [{"role": "Modèles et évaluation"}, {"role": "Agents et orchestration"}]
    blank = '<span class="todo">à compléter</span>'
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(member.get(key, '')) or blank}</td>"
                                    for key in ("nom", "email", "role")) + "</tr>" for member in members)
    return f"<table><tr><th>Membre</th><th>E-mail</th><th>Rôle</th></tr>{rows}</table>"


def main() -> None:
    browser = next((found for name in BROWSERS if (found := shutil.which(name))), None)
    if not browser:
        sys.exit("Chrome or Edge is needed to write the PDF.")
    page = HERE / "rapport.local.html"
    page.write_text((HERE / "rapport.html").read_text(encoding="utf-8").replace("{{EQUIPE}}", team_table()),
                    encoding="utf-8")
    try:
        with TemporaryDirectory(ignore_cleanup_errors=True) as profile:
            subprocess.run([browser, "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                            "--no-pdf-header-footer", f"--print-to-pdf={OUT}", page.as_uri()],
                           check=True, timeout=120, stderr=subprocess.DEVNULL)
    finally:
        page.unlink()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
