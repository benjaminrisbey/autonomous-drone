"""Asks for a flight log with the file window of Windows, which a program in WSL can open too."""

import shutil
import subprocess
from pathlib import Path

ASK = """
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$over = New-Object Windows.Forms.Form -Property @{TopMost = $true}
$ask = New-Object Windows.Forms.OpenFileDialog
$ask.Title = 'Open a flight log'
$ask.Filter = 'Flight logs|*.bbl;*.bfl;*.jsonl|All files|*.*'
if ($ask.ShowDialog($over) -eq 'OK') { $ask.FileName }
"""


def pick() -> Path | None:
    """Waits until a file is chosen. None if none was. ValueError where there is no Windows."""
    windows, translate = shutil.which("powershell.exe"), shutil.which("wslpath")
    if not windows or not translate:
        raise ValueError("a file can only be chosen on Windows. Start with its name instead")
    asked = subprocess.run(
        [windows, "-NoProfile", "-STA", "-Command", ASK], capture_output=True, check=False
    )
    chosen = asked.stdout.decode("utf-8", "replace").strip("\ufeff\r\n ")
    if asked.returncode:
        raise ValueError("Windows did not open its file window")
    if not chosen:
        return None
    there = subprocess.run([translate, "-u", chosen], capture_output=True, text=True, check=False)
    if there.returncode:
        raise ValueError(f"{chosen} can't be reached from here")
    return Path(there.stdout.rstrip("\n"))
