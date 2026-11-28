"""Write a Markdown changelog from commits reachable from the current branch."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
git = ["git", "-C", str(ROOT)]
with_commits = subprocess.run(
    [*git, "rev-parse", "--verify", "--quiet", "HEAD"], capture_output=True, check=False
)
history = "# Change history\n\nFor project milestones and Colab work, see [Team progress](PROGRESS.md).\n\n"
if with_commits.returncode == 0:
    history += subprocess.check_output(
        [*git, "log", "--date=short", "--format=- %ad · %an · %h · %s",
         "--fixed-strings", "--invert-grep", "--grep=chore: update change history [skip ci]"],
        text=True,
    )
else:
    history += "No commits yet.\n"
(ROOT / "CHANGELOG.md").write_text(history, encoding="utf-8")
