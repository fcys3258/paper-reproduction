"""Grade all test runs by checking assertion patterns against output files."""
import json, re, os, glob

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
EVALS_PATH = os.path.join(os.path.dirname(WORKSPACE), "paper-reproduction", "evals", "evals.json")

with open(EVALS_PATH, encoding='utf-8') as f:
    evals_data = json.load(f)

eval_assertions = {e["id"]: e["assertions"] for e in evals_data["evals"]}

eval_dirs = {
    1: "eval-1-cm-paper",
    2: "eval-2-broken-code",
    3: "eval-3-beginner",
}

results = {}

for eval_id, dirname in eval_dirs.items():
    for config in ["with_skill", "without_skill"]:
        run_dir = os.path.join(WORKSPACE, "iteration-1", dirname, config, "outputs")
        grading = {"assertions": [], "total_passed": 0, "total": 0}

        # Collect all text from output files
        all_text = ""
        for fname in ["paper_analysis.md", "reproduction_plan.md", "reflection.md"]:
            fpath = os.path.join(run_dir, fname)
            if os.path.exists(fpath):
                with open(fpath, encoding='utf-8', errors='replace') as f:
                    all_text += f.read() + "\n"

        assertions = eval_assertions.get(eval_id, [])
        for a in assertions:
            pattern = a.get("pattern", "")
            passed = bool(re.search(pattern, all_text, re.IGNORECASE | re.DOTALL))
            grading["assertions"].append({
                "text": a["text"],
                "passed": passed,
                "evidence": f"Pattern '{pattern}' {'found' if passed else 'NOT found'} in outputs"
            })
            if passed:
                grading["total_passed"] += 1
            grading["total"] += 1

        # Save grading.json
        grading_path = os.path.join(os.path.dirname(run_dir), "grading.json")
        with open(grading_path, 'w', encoding='utf-8') as f:
            json.dump(grading, f, indent=2, ensure_ascii=False)

        key = f"eval-{eval_id}-{config}"
        pass_rate = grading["total_passed"] / max(grading["total"], 1)
        results[key] = {"pass_rate": pass_rate, "total_passed": grading["total_passed"], "total": grading["total"]}
        print(f"{key}: {grading['total_passed']}/{grading['total']} passed ({pass_rate:.0%})")

print("\n--- Summary ---")
for k, v in sorted(results.items()):
    print(f"{k}: {v['pass_rate']:.0%} ({v['total_passed']}/{v['total']})")
