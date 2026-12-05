import hashlib


def released_evaluation_input(case):
    prompt = case.get("public_prompt", case["question"])
    if prompt == case["question"]:
        return case
    if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != case.get("public_prompt_sha256"):
        raise ValueError(f"Formatted public prompt failed its release hash for {case['case_id']}.")
    return {**case, "question": prompt}
