import os
os.environ["DEEPSEEK_API_KEY"] = "sk-xxx"  # deepseek

import json
import sys
import argparse
import re

program_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.llm_client as llm_client
from tqdm import tqdm
import threading
from typing import List, Dict, Any
import time
from functools import wraps

MODEL_CLIENT = None

output_lock = threading.Lock()
file_lock = threading.Lock()

cwe_descriptions = {
    "CWE-20": "Improper Input Validation: The product receives input or data, but it does not validate or incorrectly validates that the input has the properties that are required to process the data safely and correctly.",
    "CWE-125": "Out-of-bounds Read: The product reads data past the end, or before the beginning, of the intended buffer.",
    "CWE-264": "Permissions, Privileges, and Access Controls: Weaknesses in this category are related to the management of permissions, privileges, and other security features that are used to perform access control.",
    "CWE-200": "Exposure of Sensitive Information to an Unauthorized Actor: The product exposes sensitive information to an actor that is not explicitly authorized to have access to that information.",
    "CWE-401": "Missing Release of Memory after Effective Lifetime: The product does not sufficiently track and release allocated memory after it has been used, making the memory unavailable for reallocation and reuse.",
    "CWE-119": "Improper Restriction of Operations within the Bounds of a Memory Buffer: The product performs operations on a memory buffer, but it can read from or write to a memory location that is outside of the intended boundary of the buffer.",
    "CWE-362": "Concurrent Execution using Shared Resource with Improper Synchronization ('Race Condition'): The product contains a code sequence that can run concurrently with other code, and the code sequence requires temporary, exclusive access to a shared resource, but a timing window exists in which the shared resource can be modified by another code sequence that is operating concurrently.",
    "CWE-416": "Use After Free: Referencing memory after it has been freed can cause a program to crash, use unexpected values, or execute code.",
    "CWE-476": "NULL Pointer Dereference: A NULL pointer dereference occurs when the application dereferences a pointer that it expects to be valid, but is NULL, typically causing a crash or exit.",
    "CWE-787": "Out-of-bounds Write: The product writes data past the end, or before the beginning, of the intended buffer."
}


def add_line_numbers(code_text):
    lines = code_text.splitlines()
    width = len(str(len(lines)))

    numbered_lines = []
    for i, line in enumerate(lines, start=1):
        numbered_lines.append(f"{i:>{width}}: {line}")

    return "\n".join(numbered_lines)


class JsonRepair:
    def __init__(self):
        pass

    def repair(self, broken_json_str: str) -> str:
        import json_repair
        try:
            repaired_str = json_repair.repair_json(broken_json_str, return_objects=False)
            return repaired_str
        except Exception as e:
            print(f"json_repair failed: {e}")
            return broken_json_str
        

def retry_on_failure(max_retries: int = 5, delay: float = 1.0):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        print(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
                        time.sleep(delay)
                    continue
            raise last_exception

        return wrapper

    return decorator


def parse_args():
    # [20, 119, 125, 200, 264, 362, 401, 416, 476, 787]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file_name", type=str, default="linux_kernel_CWE-362_knowledge.json")
    parser.add_argument("--output_file_name", type=str, default="linux_kernel_CWE-362_knowledge.json")
    parser.add_argument("--model_name", type=str, default="deepseek-chat")
    parser.add_argument(
        '--model_settings',
        type=str,
        default="temperature=1",
        help=(
            'The settings of the model, format is a key-value pair separated by ";". '
            'e.g. "temperature=0.2;max_tokens=1024;stream=true"'
        )
    )
    parser.add_argument(
        '--thread_pool_size',
        type=int,
        default=50,
        help="Size of thread pool when detecting"
    )
    parser.add_argument(
        '--retry_time',
        type=int,
        default=5,
        help="Number of retries when API call fails"
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Whether to resume from a checkpoint.'
    )
    args = parser.parse_args()
    args.model_settings = llm_client.parse_kv_string_to_dict(args.model_settings)
    return args


def generate_guidance_prompt(item):
    """
    利用丰富的现有知识生成高质量的 Verification Guidance
    """

    # 1. 提取已有信息
    vul_behavior = item.get("vulnerability_behavior", {})

    # # 从 behavior 中提取细节
    # cause_desc = vul_behavior.get("specific_code_behavior_causing_vulnerability", "N/A")
    # trigger = vul_behavior.get("trigger_condition", "N/A")
    #
    # solution = item.get("solution", "N/A")

    # 2. 提取代码上下文 (这是关键升级)
    code_before = item.get("code_before_change", "")
    code_after = item.get("code_after_change", "")

    # 提取 Diff 信息 (如果 modified_lines 存在)
    diff_info = ""
    if "modified_lines" in item:
        added = item["modified_lines"].get("added", [])
        deleted = item["modified_lines"].get("deleted", [])
        diff_info = f"Deleted Lines: {json.dumps(deleted)}\nAdded Lines: {json.dumps(added)}"

    prompt = rf"""
# Role Definition
You are an expert Security Knowledge Engineer.
Your task is to convert Raw CVE Data into structured CS-FEF Knowledge Capsules.
CRITICAL GOAL: Generate two independent data payloads (C2 & C5) with high semantic precision.

# INPUT DATA ANALYSIS
You will receive a JSON object containing:
1.  `vul_behavior`: High-level explanation of the bug.
2.  `code_before_change` / `code_after_change`: Full context.
3.  `diff_info`: The exact diff (Added/Deleted).


# TRANSFORMATION LOGIC

## Part 1: Hazard Analysis (For C2)
*   Multi-line Chains: Extract the Chronological Sequence of bad events.
*   Sink Pattern Extraction (Code Anchoring):
    *   Identify the exact lines in the `deleted` or `code_before_change` section that cause the bug.
    *   Keep Code Verbatim: Include specific variable names, operators (`=`, `->`), and function calls (`func()`).
    *   *Bad Example*: "The pointer is set to null."
    *   *Good Example*: "Assignment `req->work.files = NULL` without prior cleanup."
*   Role Abstraction: Identify The Victim and The Actor.
*   Constraint: Map to 6 CS-FEF Dimensions.

## Part 2: Fix Analysis (For C5)
*   Fix Logic:
    *   DELETION: Removing unsafe logic.
    *   INSERTION: Adding a Guard/Lock/Sanitizer.
    *   REPLACEMENT: Changing API or Logic.
    *   RELOCATION: Moving code (e.g., inside a lock).
*   Golden Pattern: Describe the Abstract Structure of the fix (e.g., `if (check) {{ use(); }}` or `safe_api(dst, src, len)`), NOT the exact C code.
*   Anchoring: For Insertions/Relocations, specify the Relative Position (Preceding/Enclosing).

# INSTRUCTION
Generate a SINGLE JSON object.
*   Rule 1: `c2_hazard_data` contains NO fix info.
*   Rule 2: `c5_fix_data` contains NO trigger info.
*   Rule 3: `sink_pattern` must be a LIST of strings in strictly Chronological Order.
*   Rule 4 (Code Preservation): In `syntax_pattern`, retain critical C/C++ syntax. Do not fully paraphrase into English.

---

### OUTPUT FORMAT
Output in 3 parts.

Part 1: Step-by-step Analysis Log

Part 2: Separator
######

Part 3: JSON
Output your summary in the following JSON format ONLY (no markdown surrounding the JSON). 
Use the following JSON structure:

```json
{{
  "c2_hazard_data": {{
    "vulnerability_behavior": "<String: Dynamic failure description>",
    "trigger_condition": "<String: Prerequisites>",
    "sink_pattern": {{
      "syntax_pattern": [
        "<String: Step 1 (e.g. 'kfree(skb)')>",
        "<String: Step 2 (e.g. 'use(skb->data)')>"
      ],
      "abstract_roles": [
        "<String: Role 1 (The Victim)>", 
        "<String: Role 2 (The Actor)>"
      ]
    }},
    "knowledge_core": {{
      "constraint_category": "Spatial | Temporal | State | Atomicity | Authority | Confidentiality",
      "missing_safety_condition": "<String: The Demand>"
    }}
  }},
  "c5_fix_data": {{
    "context_for_verification": {{
      "vulnerability_behavior": "<String: Copy from C2>",
      "abstract_roles": ["<String: Copy from C2>"]
    }},
    "fix_strategy": {{
      "fix_type": "DELETION | INSERTION | REPLACEMENT | RELOCATION",
      "description": "<String: How it was fixed>",
      "golden_pattern": "<String: Abstract Logic Structure (Pseudo-code)>",
      "verification_points": {{
        "positive_must_have": ["<String: New Code Snippet 1>"],
        "negative_must_remove": ["<String: Old Bad Code Snippet>"],
        "location_anchor": "<String: RELATION + CONTEXT (e.g., 'Enclosing the assignment' or 'Preceding the memcpy')>"
      }}
    }}
  }}
}}
```

Given a known vulnerability case (CVE-ID: {item.get('CVE_id', 'Unknown')}).
Please analyze the following code and generate the JSON output.

### DATA INPUT
Vulnerability Context
- vul_behavior: 
{vul_behavior}

- `code_before_change`:
```c
{add_line_numbers(code_before)}
```
 
- `code_after_change`:
```c
{add_line_numbers(code_after)}
```

- diff_info: 
{diff_info}

"""
    return prompt


def json_repair(llm_response):
    repairer = JsonRepair()
    fixed_json = repairer.repair(llm_response)
    return fixed_json


def parse_llm_response(raw_response):
    separator = "######"

    # 1. 尝试通过分隔符分割
    if separator in raw_response:
        parts = raw_response.split(separator)
        json_part = parts[1].strip()
    else:
        raise Exception("No separator in llm_response, retry! ")

    result = json_repair(json_part)
    return result


def augment_item(args, item, output_data):
    # # 如果已经有 guidance 了，跳过
    # if "formal_verification" in item:
    #     with output_lock:
    #         output_data.append(item)
    #     return

    try:
        prompt = generate_guidance_prompt(item)
        messages = [{"role": "user", "content": prompt}]

        response = None
        for _ in range(args.retry_time):
            try:
                response = MODEL_CLIENT.generate_text(messages, args.model_settings)
                response = parse_llm_response(response)
                if response: break
            except Exception as e:
                print("ERR:", e)
                temp_prompt = "\nMake the reasoning concise and the output conform to the format."
                messages[-1]["content"] = messages[-1]["content"] + temp_prompt
                time.sleep(1)

        if response:
            # 解析 JSON
            import re
            try:
                # 尝试直接解析
                item["formal_verification"] = json.loads(response)
            except json.JSONDecodeError:
                # 尝试提取 JSON 部分
                match = re.search(r"\{.*\}", response, re.DOTALL)
                if match:
                    json_str = match.group(0)
                    try:
                        guidance_json = json.loads(json_str)
                        item["formal_verification"] = guidance_json
                    except:
                        print(f"JSON Parse Error for {item.get('id')}")

        with output_lock:
            output_data.append(item)
            # 实时保存 (可选)
            with file_lock:
                with open(f"{program_path}/output/aug_knowledge4/{args.output_file_name}", "w", encoding="utf8") as f:
                    json.dump(output_data, f, indent=4)

    except Exception as e:
        print(f"Error augmenting item {item.get('id')}: {e}")
        # 出错了也把原数据存回去，防止丢失
        with output_lock:
            output_data.append(item)


def generate_extract_prompt(CVE_id, CVE_description, modified_lines, code_before_change, code_after_change):
    prefix_str = f"""This is a code snippet with a vulnerability {CVE_id}:
'''
{code_before_change}
'''
The vulnerability is described as follows:
{CVE_description}
"""

    # extract purpose prompt
    purpose_prompt = f"""{prefix_str}
What is the purpose of the function in the above code snippet? \
Please summarize the answer in one sentence with following format: Function purpose: \"\"
"""

    # extract function prompt
    function_prompt = f"""{prefix_str}
Please summarize the functions of the above code snippet in the list format without other \
explanation: \"The functions of the code snippet are: 1. 2. 3.\"
"""

    # extract analysis prompt
    analysis_prompt = f"""{prefix_str}
The correct way to fix it is by adding/deleting\n'''\n{modified_lines}\n'''\n."""

    if modified_lines["added"] != []:
        analysis_prompt += f"""The code after modification is as follows:\n'''\n{code_after_change}\n'''\n"""

    analysis_prompt += """Why is the above modification necessary?"""

    knowledge_extraction_prompt = """
I want you to act as a vulnerability detection expert and organize vulnerability knowledge based on the above \
vulnerability repair information. Please summarize the generalizable specific behavior of the code that \
leads to the vulnerability and the specific solution to fix it. Format your findings in JSON.
Here are some examples to guide you on the level of detail expected in your extraction:
Example 1:
{
    "vulnerability_behavior": {
        'preconditions_for_vulnerability': 'Lack of proper handling for asynchronous events during device removal process.',
        'trigger_condition': 'A physically proximate attacker unplugs a device while the removal function is executing, \
leading to a race condition and use-after-free vulnerability.',
        'specific_code_behavior_causing_vulnerability': 'The code does not cancel pending work associated with a specific \
functionality before proceeding with further cleanup during device removal. This can result in a use-after-free scenario if \
the device is unplugged at a critical moment.'
    }, 
    'solution': 'To mitigate the vulnerability, it is necessary to cancel any pending work related to the specific \
functionality before proceeding with further cleanup during device removal. This ensures that the code handles asynchronous \
events properly and prevents the use-after-free vulnerability. In this case, the solution involves adding a line to cancel the \
pending work associated with the specific functionality before continuing with the cleanup process.'
},
Note that in the 'solution' field of your response's JSON, the solution should be described in natural language format. Do not nest dictionaries or arrays within the 'solution' field. Plus, do not nest within other field either. Your answer should be exactly the same format as the example we provide.
Please be mindful to omit specific resource names in your descriptions to ensure the knowledge remains generalized. \
For example, instead of writing mutex_lock(&dmxdev->mutex), simply use mutex_lock.

"""

    return purpose_prompt, function_prompt, analysis_prompt, knowledge_extraction_prompt


def get_dict(vul_knowledge_output):
    # Extract content after "vulnerability_behavior"
    vul_knowledge_output = vul_knowledge_output.split("\"vulnerability_behavior\"")[1]
    vul_knowledge_output = "{\"vulnerability_behavior\"" + vul_knowledge_output
    if "\n```" in vul_knowledge_output:
        vul_knowledge_output = vul_knowledge_output.split("\n```")[0]
    return json.loads(vul_knowledge_output)


def extract_knowledge(args, item, output_data: List[Dict[str, Any]]) -> None:
    try:
        global MODEL_CLIENT

        def generate_with_retry(prompt_dict, settings):
            last_exception = None
            for attempt in range(args.retry_time):
                try:
                    return MODEL_CLIENT.generate_text(prompt_dict, settings)
                except Exception as e:
                    last_exception = e
                    if attempt < args.retry_time - 1:
                        print(f"Attempt {attempt + 1}/{args.retry_time} failed: {str(e)}")
                        time.sleep(1.0)
                    continue
            raise last_exception

        purpose_prompt, function_prompt, analysis_prompt, knowledge_extraction_prompt = generate_extract_prompt(
            item["cve_id"],
            item["cve_description"],
            item["function_modified_lines"],
            item["code_before_change"],
            item["code_after_change"]
        )

        purpose_prompt_dict = llm_client.generate_simple_prompt(purpose_prompt)
        # print(purpose_prompt_dict)
        purpose_output = generate_with_retry(purpose_prompt_dict, args.model_settings)
        # print("get purpose output")

        function_prompt_dict = llm_client.generate_simple_prompt(function_prompt)
        function_output = generate_with_retry(function_prompt_dict, args.model_settings)
        # print("get function output")

        messages = llm_client.generate_simple_prompt(analysis_prompt)
        analysis_output = generate_with_retry(messages, args.model_settings)
        # print("get analysis output")

        messages.append({"role": "assistant", "content": analysis_output})
        messages.append({"role": "user", "content": knowledge_extraction_prompt})
        # print("get knowledge extraction prompt")
        knowledge_extraction_output = generate_with_retry(messages, args.model_settings)
        # print("get knowledge extraction output")
        output_dict = get_dict(knowledge_extraction_output)
        output_dict["analysis"] = analysis_output
        output_dict["purpose"] = llm_client.extract_LLM_response_by_prefix(
            purpose_output,
            "Function purpose:"
        )
        output_dict["function"] = llm_client.extract_LLM_response_by_prefix(
            function_output,
            "The functions of the code snippet are:"
        )

        output_dict["CVE_id"] = item["cve_id"]
        output_dict["id"] = item["id"]
        output_dict["code_before_change"] = item["code_before_change"]
        output_dict["code_after_change"] = item["code_after_change"]
        output_dict["modified_lines"] = item["function_modified_lines"]

        if "solution" in output_dict["vulnerability_behavior"]:
            output_dict["solution"] = output_dict["vulnerability_behavior"]["solution"]

        output_dict["preconditions_for_vulnerability"] = output_dict["vulnerability_behavior"][
            "preconditions_for_vulnerability"]
        output_dict["trigger_condition"] = output_dict["vulnerability_behavior"]["trigger_condition"]
        output_dict["specific_code_behavior_causing_vulnerability"] = output_dict["vulnerability_behavior"][
            "specific_code_behavior_causing_vulnerability"]

        with output_lock:
            output_data.append(output_dict)
            with file_lock:
                with open(f"{program_path}/output/knowledge/{args.output_file_name}", "w", encoding="utf8") as f:
                    json.dump(output_data, f, indent=4)
    except Exception as e:
        print(f"Error occurred while processing item {item['id']}: {str(e)}")
        return


def process_item(args, item, output_data):
    if item["id"] not in resume_set:
        extract_knowledge(args, item, output_data)


def extract_knowledge_pipeline(args):
    global MODEL_CLIENT, resume_set
    MODEL_CLIENT = llm_client.get_llm_client(args.model_name)
    # print(MODEL_CLIENT)
    # print(args.model_name)
    print(MODEL_CLIENT.model_name)

    with open(f"{program_path}/data/train/{args.input_file_name}", "r") as f:
        data = json.load(f)

    output_data = []
    resume_set = set()

    if args.resume:
        if os.path.exists(f"{program_path}/output/knowledge/{args.output_file_name}"):
            with open(f"{program_path}/output/knowledge/{args.output_file_name}", "r", encoding="utf8") as f:
                output_data = json.load(f)
                resume_set = set([item["id"] for item in output_data])

    for item in tqdm(data):
        process_item(args, item, output_data)


if __name__ == "__main__":
    args = parse_args()
    # extract_knowledge_pipeline(args)
    MODEL_CLIENT = llm_client.get_llm_client(args.model_name)

    input_path = f"{program_path}/output/knowledge/{args.input_file_name}"
    output_path = f"{program_path}/output/aug_knowledge/{args.output_file_name}"

    with open(input_path, "r", encoding="utf8") as f:
        data = json.load(f)

    output_data = []

    # 使用多线程加速
    from concurrent.futures import ThreadPoolExecutor

    print(f"Augmenting {len(data)} items...")

    # for item in tqdm(data):
    #     augment_item(args, item, output_data)

    with ThreadPoolExecutor(max_workers=args.thread_pool_size) as executor:
        list(tqdm(executor.map(lambda item: augment_item(args, item, output_data), data), total=len(data)))

    # 最终保存
    with open(output_path, "w", encoding="utf8") as f:
        json.dump(output_data, f, indent=4)
    print(f"Saved augmented knowledge to {output_path}")
