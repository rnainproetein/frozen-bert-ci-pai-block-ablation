from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "report_new.txt"
text = path.read_text(encoding="utf-8")
errors = []

# Environment balance.
stack = []
for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
    kind, env = match.groups()
    if kind == "begin":
        stack.append((env, text.count("\n", 0, match.start()) + 1))
    elif not stack or stack[-1][0] != env:
        errors.append(f"Unmatched end{{{env}}} at line {text.count(chr(10), 0, match.start()) + 1}")
    else:
        stack.pop()
for env, line in stack:
    errors.append(f"Unclosed begin{{{env}}} at line {line}")

# Brace balance, ignoring escaped braces and comment lines.
brace_depth = 0
for lineno, raw_line in enumerate(text.splitlines(), 1):
    line = re.sub(r"(?<!\\)%.*", "", raw_line)
    line = re.sub(r"\\[{}]", "", line)
    brace_depth += line.count("{") - line.count("}")
    if brace_depth < 0:
        errors.append(f"Negative brace depth at line {lineno}")
        brace_depth = 0
if brace_depth:
    errors.append(f"Final brace depth is {brace_depth}")

labels = set(re.findall(r"\\label\{([^}]+)\}", text))
refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
missing_labels = sorted(refs - labels)
if missing_labels:
    errors.append(f"Missing labels: {missing_labels}")

bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
cites = set()
for group in re.findall(r"\\cite\{([^}]+)\}", text):
    cites.update(key.strip() for key in group.split(","))
missing_bibitems = sorted(cites - bibitems)
if missing_bibitems:
    errors.append(f"Missing bibliography entries: {missing_bibitems}")

images = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)
for image in images:
    if not (ROOT / image).is_file():
        errors.append(f"Missing image: {image}")

required = [
    r"0.6669 \pm 0.0350",
    "0.8072",
    "0.1403",
    "all 15 input-by-seed comparisons",
    "improves over \\texttt{Full} in all 15 paired comparisons",
    "0.0365 to 0.0717",
    "5d7ca60b14cc51422e0bd0786b6a25e77552fe7d0b63c2de7111caa6d2094b00",
    "ec34ac43866a3bdc0da99b27a4cffef9e1f130dfe6ca4f88949ff079fae0551e",
    "884d450a46f6e8b3ede7322decdcdfb1b8ceeb02f9f925284ca993802bbe58ac",
    "6ff05f686a32255f34ae3c9f85c07ced917912e4e56ddd0ba961016a91f951cc",
    "105 result files, 210 prediction files, 325{,}080 prediction records",
    "bash scripts/cloud_overnight.sh",
    "python scripts/train_feature_baselines.py",
    "python scripts/aggregate_results.py",
    "python scripts/analyze_cloud_results.py",
    "4.271 GPU-hours",
]
for item in required:
    if item not in text:
        errors.append(f"Missing required content: {item}")

if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text):
    errors.append("CJK characters found")
if "RESULT" in text:
    errors.append("RESULT placeholder found")

main = text.split(r"\clearpage", 1)[0]
main_sections = re.findall(r"\\section\{([^}]+)\}", main)
expected_sections = [
    "Introduction", "Related Work", "Methodology", "Experiments",
    "Discussion and Limitations", "Conclusion",
]
if main_sections != expected_sections:
    errors.append(f"Unexpected main sections: {main_sections}")

appendix = text.split(r"\appendix", 1)[1]
appendix_sections = re.findall(r"\\section\{([^}]+)\}", appendix)
expected_appendices = [
    "Secondary Metrics and Baseline Details",
    "Reproducibility Materials",
]
if appendix_sections != expected_appendices:
    errors.append(f"Unexpected appendix sections: {appendix_sections}")

label_list = re.findall(r"\\label\{([^}]+)\}", text)
if len(label_list) != len(labels):
    errors.append("Duplicate labels found")

intro = main.split(r"\section{Introduction}", 1)[1].split(r"\section{Related Work}", 1)[0]
if "fig0_method_protocol.png" in intro:
    errors.append("Method flowchart remains in Introduction")
if not (main.index(r"\section{Methodology}") < main.index("fig0_method_protocol.png") < main.index(r"\section{Experiments}")):
    errors.append("Method flowchart is not inside Methodology")
if r"\noindent\textbf{Contributions.}" not in main:
    errors.append("Contributions paragraph missing from main text")
if r"\subsection" in intro:
    errors.append("Unexpected subsection in Introduction")
if r"\subsubsection" in main:
    errors.append("Space-consuming subsubsection remains in main text")
for spacing_command in [r"\setlength{\parindent}{1em}", r"\setlength{\parskip}{0pt}", r"\setlength{\intextsep}"]:
    if spacing_command not in text:
        errors.append(f"Missing compact-layout setting: {spacing_command}")

reprobox_count = len(re.findall(r"\\begin\{reprobox\}", text))
if reprobox_count != 7:
    errors.append(f"Expected 7 reproduction boxes, found {reprobox_count}")
if r"\begin{verbatim}" in text or r"\end{verbatim}" in text:
    errors.append("Unboxed verbatim environment remains")
if r"\usepackage[most]{tcolorbox}" not in text:
    errors.append("Required tcolorbox package missing")
nonlocal_floats = re.findall(r"\\begin\{(?:figure|table)\}(?!\[!htb\])", text)
if nonlocal_floats:
    errors.append(f"Floats without nearby [!htb] placement: {len(nonlocal_floats)}")

print(f"Main sections: {main_sections}")
print(f"Appendix sections: {appendix_sections}")
print(f"Labels: {len(labels)}; refs: {len(refs)}; bibliography entries: {len(bibitems)}; cited keys: {len(cites)}")
print(f"Images ({len(images)}): {images}")
print(f"Reproduction boxes: {reprobox_count}")
print(f"Total lines: {len(text.splitlines())}")
if errors:
    print("CHECK FAILED")
    for error in errors:
        print(f"- {error}")
    raise SystemExit(1)
print("All structural and content checks passed.")
