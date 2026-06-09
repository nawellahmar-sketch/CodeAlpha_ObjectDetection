"""
Run this script from inside your CodeAlpha_ObjectDetection folder.
It will push all your files to GitHub automatically.

Usage:
    python upload_to_github.py
"""

import subprocess
import sys
import os

REPO_URL = "https://github.com/nawellahmar-sketch/CodeAlpha_ObjectDetection.git"

def run(command):
    print(f"\n>> {command}")
    result = subprocess.run(command, shell=True, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode

def main():
    # Make sure we're in the right folder
    folder = os.path.basename(os.getcwd())
    print(f"Current folder: {os.getcwd()}")

    # Check if git is available
    if run("git --version") != 0:
        print("\n[ERROR] Git is not installed.")
        print("Download it from: https://git-scm.com/download/win")
        sys.exit(1)

    print("\n Starting upload to GitHub...\n")

    run("git init")
    run("git add .")
    run('git commit -m "Task 4: Object Detection and Tracking"')
    run("git branch -M main")
    run(f"git remote remove origin")           # remove if already exists
    run(f"git remote add origin {REPO_URL}")
    code = run("git push -u origin main --force")

    if code == 0:
        print("\n✅ Done! Your project is now on GitHub.")
        print(f"🔗 {REPO_URL.replace('.git', '')}")
    else:
        print("\n❌ Push failed. You may need to log in.")
        print("Run this in PowerShell to login:")
        print("   git config --global user.email 'you@example.com'")
        print("   git config --global user.name 'Your Name'")
        print("Then run this script again.")

if __name__ == "__main__":
    main()
