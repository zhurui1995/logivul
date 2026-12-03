import os
import random
import json
import sys
import argparse
import re
from pathlib import Path

program_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import utils.bm25_retriever as bm25_retriever
import utils.llm_client as llm_client
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tqdm import tqdm


trail_name = os.environ.get("TRAIL_NAME", "detect") 

LLM_CLIENT = None
SUMMARY_LLM_CLIENT = None
output_lock = threading.Lock()
file_lock = threading.Lock()


GLOBAL_REBUILT_RESPONSE = True
counter_lock = threading.Lock()

token_counter = {
    "c1":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c2":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c3":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c4":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c5":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c6":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
}

# Global retriever and knowledge base
GLOBAL_PURPOSE_RETRIEVER = None
GLOBAL_FUNCTION_RETRIEVER = None
GLOBAL_CODE_RETRIEVER = None
GLOBAL_CVE_KNOWLEDGE_DICT = None

retrieve_weight = {
    "purpose": 1,
    "function": 1,
    "code": 1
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


def generate_extraction_prompt(code_snippet):
    prefix_str = f"""This is a code snippet: \n{code_snippet}\n"""
    # extract purpose prompt
    purpose_prompt = prefix_str + (
        "What is the purpose of the function in the above code snippet? "
        "Please summarize the answer in one sentence with the following format: "
        "Function purpose: \"\""
    )

    # extract function prompt
    function_prompt = prefix_str + (
        "Please summarize the functions of the above code snippet "
        "in the list format without other explanation: "
        "\"The functions of the code snippet are: 1. 2. 3.\""
    )

    return purpose_prompt, function_prompt


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file_name", type=str, required=True)
    parser.add_argument("--knowledge_file_name", type=str, required=True)
    parser.add_argument("--output_file_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--summary_model_name", type=str, required=True)
    parser.add_argument("--retrieval_top_k", type=int, default=20)
    parser.add_argument(
        '--early_return',
        action='store_true',
        default=True,
        help="Whether to return early when solution output is YES."
    )
    parser.add_argument(
        '--max_knowledge',
        type=int,
        default=5,
        help='Final MAX value of knowledge used for detection'
    )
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
        default=48,  # default=20,45
        help="Size of thread pool when detecting"
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Whether to resume from a checkpoint.'
    )
    parser.add_argument(
        '--retry_times',
        type=int,
        default=5,
        help="Number of retry attempts for LLM API calls"
    )
    args = parser.parse_args(argv)
    args.model_settings = llm_client.parse_kv_string_to_dict(args.model_settings)
    return args


def retrieve_knowledge_by_cve(args, code_snippet, purpose, function):
    global GLOBAL_PURPOSE_RETRIEVER, GLOBAL_FUNCTION_RETRIEVER, GLOBAL_CODE_RETRIEVER, GLOBAL_CVE_KNOWLEDGE_DICT

    # Use global retrievers for global knowledge retrieval
    purpose_index = GLOBAL_PURPOSE_RETRIEVER.search(purpose, top_n=args.retrieval_top_k)
    function_index = GLOBAL_FUNCTION_RETRIEVER.search(function, top_n=args.retrieval_top_k)
    code_index = GLOBAL_CODE_RETRIEVER.search(code_snippet, top_n=args.retrieval_top_k)

    with open(f"{program_path}/output/aug_knowledge/{args.knowledge_file_name}", "r", encoding="utf8") as f:
        knowledge_data = json.load(f)

    cve_knowledge_dict = GLOBAL_CVE_KNOWLEDGE_DICT

    purpose_cve_list = []
    function_cve_list = []
    code_cve_list = []

    for index in purpose_index:
        if knowledge_data[index]["CVE_id"] not in purpose_cve_list:
            purpose_cve_list.append(knowledge_data[index]["CVE_id"])

    for index in function_index:
        if knowledge_data[index]["CVE_id"] not in function_cve_list:
            function_cve_list.append(knowledge_data[index]["CVE_id"])

    for index in code_index:
        if knowledge_data[index]["CVE_id"] not in code_cve_list:
            code_cve_list.append(knowledge_data[index]["CVE_id"])

    ### start to rank the knowledge

    cve_retrieved_list = list(set(purpose_cve_list + function_cve_list + code_cve_list))

    # Rank the retrieved CVEs
    cve_id_dict = {}
    for cve_id in cve_retrieved_list:
        cve_id_dict[cve_id] = 0
        p_index = purpose_cve_list.index(cve_id) if cve_id in purpose_cve_list else len(purpose_cve_list)
        f_index = function_cve_list.index(cve_id) if cve_id in function_cve_list else len(function_cve_list)
        c_index = code_cve_list.index(cve_id) if cve_id in code_cve_list else len(code_cve_list)
        cve_id_dict[cve_id] += p_index * retrieve_weight["purpose"] + \
                               f_index * retrieve_weight["function"] + \
                               c_index * retrieve_weight["code"]

    # Sort by weight in ascending order
    sorted_cve_list = [item[0] for item in sorted(cve_id_dict.items(), key=lambda x: x[1], reverse=False)]

    final_knowledge_list = []

    for cve_id in sorted_cve_list:
        items = cve_knowledge_dict[cve_id]
        # Extract purpose, function, code of all knowledge items under the current CVE
        item_purpose_list = [item["purpose"] for item in items]
        item_function_list = [item["function"] for item in items]
        item_code_list = [item["code_before_change"] for item in items]

        # Retrieve knowledge items within the current CVE
        item_purpose_retriever = bm25_retriever.BM25Retriever()
        item_purpose_retriever.set_corpus(item_purpose_list)
        item_purpose_index = item_purpose_retriever.search(purpose, top_n=-1)
        # item_purpose_index = GLOBAL_PURPOSE_RETRIEVER.temp_search(purpose, item_purpose_list, top_n=-1)

        item_function_retriever = bm25_retriever.BM25Retriever()
        item_function_retriever.set_corpus(item_function_list)
        item_function_index = item_function_retriever.search(function, top_n=-1)
        # item_function_index = GLOBAL_FUNCTION_RETRIEVER.temp_search(function, item_function_list, top_n=-1)

        item_code_retriever = bm25_retriever.BM25Retriever()
        item_code_retriever.set_corpus(item_code_list)
        item_code_index = item_code_retriever.search(code_snippet, top_n=-1)

        # Rank knowledge items under the current CVE
        item_score_dict = {}
        for idx, item in enumerate(items):
            # Use index as identifier
            item_score_dict[idx] = 0
            # Use index position in the original list to get position in BM25 results
            purpose_pos = item_purpose_index.index(idx) if idx in item_purpose_index else len(item_purpose_index)
            function_pos = item_function_index.index(idx) if idx in item_function_index else len(item_function_index)
            code_pos = item_code_index.index(idx) if idx in item_code_index else len(item_code_index)
            item_score_dict[idx] += purpose_pos * retrieve_weight["purpose"] + \
                                    function_pos * retrieve_weight["function"] + \
                                    code_pos * retrieve_weight["code"]

        # Sort by weight in ascending order, select the knowledge item with the smallest weight
        sorted_items = sorted(item_score_dict.items(), key=lambda x: x[1], reverse=False)
        if sorted_items:
            best_idx = sorted_items[0][0]
            best_item = items[best_idx]
            final_knowledge_list.append(best_item)

    # Return the sorted knowledge list

    ans = final_knowledge_list[:min(args.max_knowledge, len(final_knowledge_list))]

    return_knowledge_list = []

    for knowledge in ans:
        return_knowledge_list.append({
            "cve_id": knowledge["CVE_id"],
            "vulnerability_behavior": knowledge['vulnerability_behavior'],
            "solution_behavior": knowledge['solution'],
            "formal_verification": knowledge["formal_verification"],
        })

    return return_knowledge_list


def c1_generate_init_vul_analysis_llm(code_snippet):
    return rf"""
# Role Definition
You are C1, a narrowly scoped supplementary checker. Check ONLY the two patterns below; do not perform a general vulnerability scan.

# Allowed Findings
1. Uninitialized local read: a local scalar or array element is read on a concrete branch where it has not been initialized. If that object/address was passed to an unknown call on this branch before the read, do not assume the call left it uninitialized.
2. Unchecked allocation failure: a pointer assigned here by a known NULL-returning allocator (malloc, kmalloc, kzalloc, alloc_percpu) reaches a dereference without a failure guard. Check the exact allocated pointer, including a dereference through per_cpu_ptr; a check on its parent or another return value is not sufficient.
   The same failed value must demonstrably reach that use. If the pointer or its containing object passes through an unknown call first, do not assume the call leaves that value unchanged or permits its use; omit the candidate.

# Evidence and Limits
Show the local declaration/allocation, the branch condition and the actual read/dereference. Respect existing checks, assignments and early exits. Track the same object, not a similarly named variable or field.
Do not infer invalid entry pointers, unknown lookup results, external member initialization, padding, capacities, callee effects or caller guarantees. If the proposed finding depends on an unknown call's effects, omit it.
Do not report bounds arithmetic, leaks, UAF, races, authorization or other issues outside the two allowed patterns. Both allowed patterns are State issues; do not relabel them to raise their importance.

# Reporting
Add only supported findings to physical_constraints; zero findings is valid. Keep at most 3 distinct findings and 5 related_lines per entry, without filling a quota.
In reasoning_chain, name the precise failing branch and use. Preserve complete sink statements. Use the required analysis, separator and JSON even when the list is empty.

# OUTPUT FORMAT 
Always output all three parts in the following order.

Part 1: A brief summary of the retained constraint demand. 
Keep supporting evidence in the JSON fields rather than repeating the full analysis here.

Part 2: One standalone separator line containing exactly:
######

Part 3: JSON
Output a single valid JSON object containing a list of objects.
Do not use markdown blocks. Use the following structure:
```json
{{
    "physical_constraints": [
    {{
      "sink_line":  <String: e.g., '10', '10-12' (Span) or '10, 15' (Aggregation)>,
      "sink_code": ["<String: 'Line #: Verbatim code content of the sink line'>", ...],
      "related_lines": [
        "<String: 'Line #: Exact Code Content of Origin/Source/Free/Definition'>",
        "<String: 'Line #: Exact Code Content of Origin/Source/Free/Definition'>",
        ...
      ],
      "constraint_category": "Spatial | Temporal | State | Atomicity | Confidentiality | Authority | ...",
      "reasoning_chain": "<String: Explain why the sink physically demands this constraint and why local control flow fails to satisfy it>",
      "severity": "HIGH | MEDIUM | LOW",
    }}
  ]
}}
```
Empty-result rule:
If no constraint demands remain after applying the analysis and filtering rules above, replace only Part 3 with:
{{"physical_constraints": []}}
You must still output the brief analysis and the standalone ###### separator before this empty JSON object.


# DATA INPUT
## Target Function (The Subject)
Code Snippet:
'''
{add_line_numbers(code_snippet)}
'''

"""


def c2_generate_init_vul_analysis_rag_red(code_snippet, cve_knowledge):
    return rf"""
# Role Definition
You are an expert Security Researcher specializing in Semantic Vulnerability Matching.
Your goal is to bridge the gap between "Code Syntax" and "Vulnerability Logic" using Deep Semantic Understanding.
IGNORE any potential fixes, guards, or defenses. Focus ONLY on whether the *hazardous operation* (Sink) and its *unsafe context* are present.


# THEORETICAL CONTEXT: Empirical Demand Modeling & Structural Isomorphism
You are Phase 1 (Demand Modeling), operating on the principle of Inductive Vulnerability Discovery.
## 1.  Closed-World Assumption
You must operate ONLY based on the provided `RAG Knowledge`. Do NOT use your internal training data to hallucinate other CVEs or vulnerability details.

## 2. The Principle of Constraint Inheritance
If the Target Code exhibits a Causal Mechanism identical to a Historical Vulnerability, it strictly inherits the history's Safety Requirements.
*   *Logic*: A vulnerability is a Behavioral Pattern, not just a text pattern. The "Missing Safety Condition" in the historical case becomes the Constraint Demand ($\mathcal{{C}}_{{req}}$) for the Target Code.

## 3. The Standard of Structural Isomorphism (The Match Criteria)
To declare a MATCH, you must verify Structural Isomorphism across three dimensions. Keyword overlapping is insufficient.
*   Logical Isomorphism: Are the prerequisites (e.g., Concurrency, Async, Taint Source) identical?
*   Topological Isomorphism: Is the Data Flow shape (Source $\to$ Transform $\to$ Sink) identical?
*   Chronological Isomorphism: Does "Time's Arrow" point in the same fatal direction? (e.g., Free $\to$ Use, NOT Use $\to$ Free).

## 4. The Rejection of False Analogy
You are the Filter. Most RAG retrievals are mere "Lexical Similarities" (False Analogies).
*   Rule: If the Target Code lacks the *capability* to fail in the way history describes (e.g., single-threaded code cannot have a Race Condition), you MUST reject it as IRRELEVANT.

## 5. The Logic Flow
$$ \text{{Match}} = (\text{{Root Logic}} \land \text{{Chronological Order}} \land \text{{Archetype Fit}}) $$


# ANALYSIS METHODOLOGY: Vulnerability Archetypes
## 1. Analyze *HOW* the Target matches the History using these 5 Defect Archetypes:
*   Type A: API Misuse (The Signature Trap)
    *   *Focus*: Interface Violation.
    *   *Check*: Does Target use the exact vulnerable API signature (e.g., wrong flags, deprecated function, wrong argument types) described in History?
*   Type B: Atomicity Violation (The Gap Trap)
    *   *Focus*: Concurrency / Time-of-Check Time-of-Use (TOCTOU).
    *   *Check*: Does Target access shared resources *outside* the critical section or *before* the lock?
*   Type C: Sequencing Error (The Bad Order / Missing Step Trap)
    *   *Focus*: Lifecycle & Prerequisites.
    *   *Check*: 
        1. Wrong Order: Use after Free (UAF), Double Free.
        2. Missing Prerequisite: Use without Null Check, Action without Auth Check (Privilege), Allocation without Free (Leak).
*   Type D: Data Flow Error (The Taint Trap)
    *   *Focus*: Path & Propagation.
    *   *Check*: Does the Target follow a specific dangerous path? 
    *   *Scenarios*: Tainted Input $\to$ Command Injection; Sensitive Data $\to$ Log/User (Info Leak).
*   Type E: Arithmetic & Logic Error (The Calculation Trap) 
    *   *Focus*: Numeric soundness & Business Logic.
    *   *Check*: 
        1. Numeric: Integer Overflow/Underflow, Off-by-one error, Divide by Zero.
        2. Logic: Incorrect conditional operator (e.g., `&` vs `&&`), Loop termination flaws.

## 2. Match Taxonomy (Confidence Levels)
*   DIRECT_PATTERN_MATCH: Syntax, variable names, and API sequence align with RAG sink pattern almost verbatim. (High Confidence).
*   SEMANTIC_SIMILARITY: Syntax differs (different variable names/wrappers), BUT it falls into the SAME Defect Archetype and exhibits the same Logic/Order Trap. (Medium Confidence).


# INSTRUCTION
1.  Semantic Distillation:
    *   Process ONLY the CVEs listed in the Retrieved Knowledge List. Do NOT output any CVE ID that is not in the Input.
    *   Target Abstraction: Before looking at the History, summarize the Target Code's Essence in one abstract sentence.
        *   *Bad*: "Line 5 calls `kfree(skb)`."
        *   *Good*: "Resource is released, but its pointer is retained and accessed later."
    *   History Abstraction: Look at the Retrieved Knowledge.
    *   Comparison: Do these two abstractions match?
2.  The Relevance Gate (Logic Filter)
    *   Prerequisite Check: Does Target environment match History (e.g., Async, Concurrency)?
    *   Chronological Check: Is the sequence of events (Time's Arrow) identical? (e.g., Check before Use vs Use before Check).
    *   Data Source & Controllability Check:
        *   Compare the Nature of the Data Source in History vs. Target.
        *   *The Question*: Does the Target Variable possess the same level of Attacker Controllability required by the History?
        *   *Mismatch Scenario*:
            *   History requires Arbitrary User Input (High Controllability, e.g., packet length, user arg).
            *   Target uses Constrained Internal State (Low Controllability, e.g., atomic counter, loop index, hardcoded constant).
    *   *Action*: If History relies on external control but Target is internally constrained, mark as IRRELEVANT.
        *   The "Fixed Code" Exception (CRITICAL):
        *   If the Target matches the Context (Variables/Function) but is MISSING the bad pattern (Sink), it might be the FIXED version.
        *   Action: Do NOT discard. Mark as MATCH. We need downstream components to verify the fix.
    *   *Decision*: If checks fail (and not Fixed Code Exception) -> Output `IRRELEVANT`.
3.   Deep Match Classification
    *   Determine DIRECT vs SEMANTIC match.
        *   DIRECT_SYNTAX_MATCH: The code looks like a copy-paste variant.
        *   SEMANTIC_SIMILARITY (The Intuition Match):
            *   The syntax is different (different APIs, variable names).
            *   BUT the Abstract Behavior (from Phase 0) is identical.
            *   *Example*: History uses `spin_lock`, Target uses `write_lock_irq`. Semantically, both are "Locking Primitives". -> MATCH.
            *   *Example*: History overflows `int`, Target overflows `short`. Semantically, both are "Numeric Boundaries". -> MATCH.
    *   Identify Type A/B/C/D/E.
4.  Demand Extraction:
    If Match:
        *   Semantic Role Mapping: Map Abstract Roles (e.g., "The Contended Resource", "The Tainted Input") to Concrete Target Variables
        *   Demand Translation: Convert the historical lesson into a  Constraint Satisfaction & Functional Equivalence Framework (CS-FEF) Constraint (Temporal, Atomicity, etc.).
5.  Output Compression:
    *   Evidence Selection: When populating `related_lines`, select ONLY Keyframes that mirror the history (e.g., The Origin/Source line, The Trigger/Free line). Max 5 lines.
    *   Handling Code Spans: If the matched Sink statement spans multiple lines (e.g., function call with args), capture the Full Range (e.g., "10-12"). Copy the complete statement into `sink_code` to preserve arguments.
    *   Cluster by Variable: If the SAME RAG case matches the SAME Defect on the SAME Variable multiple times, MERGE them (e.g., `sink_line`: "10, 15").
    *   Prioritize & Cap: Output Max 3 most relevant matches.
6.  Output as following format.


# OUTPUT FORMAT (JSON)
Output in 3 parts.

Part 1: Step-by-step concise analysis.

Part 2: Separator
######

Part 3: JSON
Output a single valid JSON object. Do not use markdown blocks.
Use the following JSON structure:
```json
{{
  "retrieved_knowledge_relevance_status": "IRRELEVANT | MATCH",
  "rag_analysis": [
    {{
      "relevance_status": "IRRELEVANT | MATCH",
      "cve_id": "<String: num of cve-id like 'CVE-XXXX' if matched.>",
      "match_type": "DIRECT_PATTERN_MATCH | SEMANTIC_SIMILARITY | OTHER",
      "defect_archetype": "API Misuse | Atomicity Violation | Sequencing Error | Data Flow Error | Arithmetic & Logic Error | ...",
      "constraint_category": "Temporal | Atomicity | Spatial | State | Authority | Confidentiality | ...",
      "semantic_abstraction": "<String: The abstract summary of Target Code.>",
      "reasoning_chain": "<String: Explain the match.>",
      "vulnerability_model_mapping": {{
        "<String: Abstract Role>": "<String: Target Variable>"
      }},
      "sink_line":  <String: e.g., '10', '10-12' (Span) or '10, 15' (Aggregation)>,
      "sink_code": ["<String: 'Line #: Verbatim code content of the sink line'>", ...],
      "related_lines": [
        "<String: 'Line #: Exact Code Content'>",
        "<String: 'Line #: Exact Code Content'>",
        ...
      ],
    }}
  ]
}}
```

Empty-result rule:
If no RAG cases match, replace only Part 3 with:
`{{"retrieved_knowledge_relevance_status": "IRRELEVANT", "rag_analysis": []}}`
You must still output the brief analysis and the standalone ###### separator before this empty JSON object.

# DATA INPUT
## 1. Target Function (The Subject)
Code Snippet:
'''
{add_line_numbers(code_snippet)}
'''
## 2. Retrieved Knowledge List 
Vulnerability Knowledge:
In a similar code scenario, the following vulnerability knowledge have been found:
'''
{json.dumps(cve_knowledge, indent=4)}
'''
"""


def c3_generate_threat_synthesizer(code_snippet, c1_llm_direct_analysis, c2_vul_analysis_rag_red):
    return rf"""
# Role Definition
You are C3, the Threat Synthesizer. Organize the C1/C2 reports into candidate safety requirements grounded in the Target Code.
Check direct facts, deduplicate equivalent requirements and label evidence completeness. Do not discover new bugs, invent causal links or decide whether a defense is sufficient.

# Fact Checking
* Match each reported object, operation and code quotation to the target. Correct unambiguous line-number errors. Reject fabricated target facts or premises directly contradicted by the code, and record the reason.
* Distinguish historical examples from claims about the current code. A C2 fixed-code candidate can remain relevant when the old bad operation has been replaced: cite the real target counterpart and preserve its knowledge association.
* Do not reject a requirement merely because a guard/cleanup is present or an upstream report calls the code fixed. C4/C5 must assess defense coverage.
* C1 reports only obvious local errors. Its silence, or the absence of a visible free, competing thread or explicit violation, is not evidence against C2. Do not apply a C1-over-C2 Physical Veto.
* Do not infer unknown caller/callee behavior, ownership, capacities or synchronization. Retain an unresolved premise as a limitation, not as a new fact.

# Merge Only Equivalent Requirements
Merge only when entries describe the same target object, failure mechanism and triggering condition.
A shared line, containing object, category or CVE alone is insufficient. Keep distinct State, Atomicity or other mechanisms separate; do not join them into a stronger compound diagnosis.
Preserve single-source reasoning. Multiple reports increase completeness only when they supply concrete missing evidence for the same mechanism; repetition is not corroboration.

# Priority = Evidence Completeness
Use evidence already supplied in the reports and code; do not perform a new vulnerability analysis. Check:
A. Target: a specific object/operation is located in the Target Code.
B. Condition: the failure condition or required safety property is explicit.
C. Connection: supplied code or knowledge gives a target-specific reason for the condition; a universal precondition such as 'pointers must be valid' is not enough.

* PRIMARY: A, B and C have specific support, with no essential premise filled by speculation. Either C1 alone or C2 alone can qualify.
* SECONDARY: The target and mechanism are concrete, but an essential contextual premise remains unsupported. State exactly what is missing.
* LOW: A target candidate is identifiable, but support is limited to surface similarity or a generic suspicion; the specific condition-to-operation connection is not established.

Priority is neither severity nor a final vulnerability verdict. A present defense does not by itself lower evidence completeness; its sufficiency is decided downstream. Source count, HIGH severity or a match label alone cannot raise priority.

# Construct the Report
* Keep descriptions as candidate safety requirements. In reasoning_chain, briefly state their supplied basis, the reason for the priority and any unresolved premise; do not invent a combined causal story or a veto result.
* Preserve actual source_components. Copy C2's cve_id unchanged into related_cve_id for its requirement, including a valid C1/C2 merge; use JSON null for C1-only items. Never attach an unrelated CVE. Keep entries separate if merging would lose different CVE associations.
* Assign unique H1, H2, ... IDs, classify by the actual mechanism, and quote the target code in sink_code/related_lines. Do not add requirements to fill the list.
* If no candidates remain, leave attack_hypotheses empty and retain any rejection records. Follow the three-part output format below.

# OUTPUT FORMAT (JSON)
Output in 3 parts.

Part 1: Explaining your concise deduction.
IMPORTANT: When verifying, write: "Report claims X at Line Y. Actual Code at Line Y is: '[CODE]' -> Verdict: [VALID/HALLUCINATION]".

Part 2: Separator
######

Part 3: JSON
Output a single valid JSON object. Do not use markdown blocks.
Use the following JSON structure:
```json
{{
  "verification_log": {{
    "details": "e.g., 'Report C1 cited Line 10 as a lock, but Line 10 is a comment.'"
  }},
  "rejected_entries": [
    {{
      "origin": "C1 | C2 | None",
      "variable": "<String>",
      "reason": "HALLUCINATION (Code mismatch) | PHYSICAL_VETO (Logic contradiction) | OTHER"
    }}
  ],
  "attack_hypotheses": [
    {{
      "hypothesis_id": "H1",
      "priority": "PRIMARY | SECONDARY | LOW",
      "source_components": ["C1"] or ["C2"] or ["C1", "C2"],
      "related_cve_id": "<String: CVE ID from C2 if applicable, else null>",
      "constraint_category": "Spatial | Temporal | State | Atomicity | Authority | Confidentiality | ...",
      "description": "<String: Concise problem statement>",
      "reasoning_chain": "<String: Unified narrative combining Physics (C1) and History (C2). Mention if Veto passed.>",
      "sink_line": "<String: e.g., '10', '10-12' (Span) or '10, 15' (Aggregation)>",
      "sink_code": ["<String: 'Line #: Verbatim code from Raw Input'>", ...],
      "related_lines": [
        "<String: 'Line #: Verbatim code from Raw Input'>",
        "<String: 'Line #: Verbatim code from Raw Input'>",
        ...
      ],
    }}
  ],
}}
```


# DATA INPUT
## 1. Target Code (Ground Truth):
'''
{add_line_numbers(code_snippet)}
'''

## 2. Report from C1 (Physical Auditor)
{json.dumps(c1_llm_direct_analysis, indent=4)}

##3. Report from C2 (Hazard Matcher)
{json.dumps(c2_vul_analysis_rag_red, indent=4)}
"""


def c4_generate_init_vul_defense_llm(code_snippet, vul_threat_synthesize):
    return rf"""
# Role Definition
You are C4. Check only active attack_hypotheses for the local proofs below in Target Function. Do not add hypotheses or declare the whole function safe.

# Allowed Local Proofs
1. Bounds: a visible declaration/allocation length and guard directly bound the exact access, or an explicit length check covers the largest index. Compare the actual values, units and paths; do not invent an external object's capacity.
2. Value range: the declared type and visible conditions exclude the specific claimed value, such as a negative index from an unsigned value. Account for casts at use; do not infer platform widths or unrelated bounds.
3. Error exit: the matching failure condition takes a return/goto path that skips the alleged dangerous operation. Follow the path to its exit. Use an exact known primitive's return convention (e.g. nonzero copy_from_user means an incomplete copy), not a different helper's convention.

# Evidence and Limits
The hypothesis states the demand; only target code establishes the proof. Cite the condition and protected operation, using the same object and every relevant path.
Equivalent arithmetic/control flow is acceptable. A proof of one clause does not resolve another clause of a combined hypothesis.
Do not reason about external contracts, unknown functions, locks, reference counts, lifecycle protocols or presumed fix intent. Do not treat unknown calls as no-ops. Other defense types are outside this task.

# Reporting
Use COMPLETELY_MITIGATED only when an allowed local proof covers the entire supplied failure condition. For incomplete or unknown coverage use NONE and state the precise limit; NONE does not prove a vulnerability.
Do not use VALID_LOCAL_CONTRIBUTION. Schema examples and unused enum values do not extend this scope. Keep supplied hypothesis IDs, do not fill a quota, and follow the existing empty-result rule when no defense is found. Always retain all three output parts.

# OUTPUT FORMAT (JSON)
Output in 3 parts.

Part 1: Step-by-step concise analysis.

Part 2: Separator
######

Part 3: JSON
Output a single valid JSON object. Do not use markdown blocks.
Use the following JSON structure:
```json
{{
  "defense_report": [
    {{
      "hypothesis_id": "<String: Matches C3 ID>",
      "defense_status": "COMPLETELY_MITIGATED | VALID_LOCAL_CONTRIBUTION | NONE",
      "mechanism_type": "UNIVERSAL_LOGIC_PATTERN | CONTROL_FLOW_STRUCTURE | LOCAL_CONTRIBUTION | NONE",
      "mechanism_description": "<String: e.g., 'Found mutex_lock wrapping the sink' or 'Early return check'>",
      "evidence_code": ["<String: Verbatim code line>"],
      "reasoning_chain": "<String: Explain WHY this mechanism satisfies the Demand logic.>"
    }}
  ]
}}
```
Empty-result rule:
If no defense is found, replace only Part 3 with:
`{{"defense_report": []}}`
You must still output the brief analysis and the standalone ###### separator before this empty JSON object.

# DATA INPUT
## 1. Target Function
Code Snippet:
'''
{add_line_numbers(code_snippet)}
'''

## 2. Attack Hypothesis List (From C3)
'''
{json.dumps(vul_threat_synthesize, indent=4)}
'''
"""


def c5_generate_init_vul_analysis_rag_blue(code_snippet, cve_knowledge, vul_threat_synthesize):
    return rf"""
# Role Definition
You are the Fix Fidelity Analyzer, an expert in Patch Verification.
Your inputs are the Attack Hypothesis List (from C3), Target Code, and RAG Fix Knowledge.
Your goal is to determine if the Target Code implements the Tier 1 Standard Fix (Golden Pattern) described in the history.


# THEORETICAL CONTEXT: Tier 1 Supply & Structural Fidelity
You operate on the Supply Side (Tier 1), verifying Historical Standard Fixes.
1.  Certified Supply (Provenance): A "Golden Pattern" is a historically proven set of constraints ($\mathcal{{C}}_{{prov}}$) known to satisfy the specific demand.
2.  Structural Fidelity (The Mechanics): A Fix is not just a line of code; it is a Topology Change. It requires:
    *   Additive Integrity: New guards/APIs must be present.
    *   Subtractive Integrity: Old unsafe logic must be removed.
    *   Scoping Integrity: The Sink must be physically moved *inside* the new protection scope (e.g., Critical Section).
    *   The Rigorous Check: A valid fix must pass strict checks on Signature, Atomicity, Dominance, and Stability.
3.  Semantic Binding (The Target): The Fix must accept the Correct Subject.
    *   *Rule*: A lock applied to variable `A` does NOT satisfy a demand on variable `B`. The Fix must target the variable identified in the Hypothesis.


# ANALYSIS METHODOLOGY
## Phase 1: Semantic Relevance Check (The Gatekeeper)
*   Objective: Does the Target Code contain *any* structural elements related to the Historical Fix?
*   Trace Search: Look at the Golden Pattern in history. Does the Target contain the Key APIs or Control Structures used?
    *   *Action*: If absolutely no trace of the fix logic -> Output `IRRELEVANT`.

## Phase 2: Golden Pattern Alignment (Structure Match)
Compare the Target Code against the fix strategy in RAG. Look for three fix types:
    *   Type A: Replacement: Switching to a safe API (e.g., `strlcpy` vs `strcpy`). 
    *   Type B: Insertion: Adding a Check, Lock, or Sanitizer *before* the Sink. 
    *   Type C: Relocation/Scoping: Moving the Sink *inside* a protected scope (e.g., inside a Lock or RCU block).
Critical Step: Role Binding: Verify the fix is applied to the Target Variable from the C3 Hypothesis.

## Phase 3: Fidelity & Completeness Check (The Detail Check)
Verify the "Mechanics":
    *   Positive Check (+): Are required *new* elements (API, Guard, Sanitizer) present?
    *   Negative Check (-): Are prohibited *old* elements (Unsafe Access) removed?
    *   Ordering & Scope (The Topological Check): 
        *   *For Atomic/Race Fixes*: Does the Critical Section (Lock...Unlock) strictly ENCLOSE all hazardous reads/writes?
        *   *For Sequence/Bounds Fixes*: Does the Guard (Check) strictly DOMINATE the Sink (execute before it)?
Execute these specific checks:
*   Check A: API Signature & Arity (The Interface)
    *   Does the API match EXACTLY? (e.g., `strcpy` -> `strlcpy`, argument types `int` -> `size_t`).
*   Check B: Control Flow Binding (The Atomicity)
    *   Is the mechanism tightly bound? (e.g., `if (func(check))` vs `if (check) func()`).
*   Check C: Structural Dominance (The Coverage)
    *   Enclosure: For Locks, is the Sink *between* Lock and Unlock?
    *   Dominance: For Checks, is the Sink *unreachable* if the Check fails?
*   Check D: Data Integrity (Stability & Sanitization)  
    *   *Stability*: Is the variable stable under concurrency? (No TOCTOU).
    *   *Sanitization*: Is memory zeroed (`memset`) or masked before export?.
*   Check E: Logic & Math Correction (The Calculation) 
    *   *Math*: Are arithmetic overflows handled? (e.g., `a+b` -> `check_add(a,b)`).
    *   *Logic*: Are comparison operators or boolean logic corrected? (e.g., `>` -> `>=`).
*   Check F: Negative Compliance (The Removal) 
    *   Are the specific Prohibited Operations (from the Vulnerable version) explicitly REMOVED?


# INSTRUCTION
You receive an attack hypotheses list and related RAG info.
Iteration Logic:
Iterate through EACH hypothesis in the list:
    1.  Check Data Availability:
        *   Does this hypothesis have a valid related_cve_id?
        *   Do we have corresponding Fix Knowledge in the RAG input?
        *   *Action*: If NO (e.g., Secondary threat from C1 only), output status `SKIPPED_NO_RAG`. Proceed to next.
    2.  Execute Phase 1 (Relevance):
        *   If RAG data exists, check if the Fix Logic applies to the context.
        *   *Action*: If irrelevant, output `IRRELEVANT`.
    3.  Execute Phase 2 (Pattern): Identify fix type and verify Role Binding.
    4.  Execute Phase 3 (Fidelity): Verify Positive/Negative changes and Role Binding.
    5.  Determine Compliance Status:
        *   EXACT_MATCH_FIX: Passes Checks AND Role Binding.
        *   BROKEN_FIX: Found traces (Phase 1), but FAILS any check (e.g., Check exists but doesn't dominate Sink, or Arity mismatch).
        *   MISMATCH_FIX: The code does NOT use the Golden Pattern at all (e.g., different mechanism).
6. Output as following format.


# OUTPUT FORMAT (JSON)
Output in 3 parts.

Part 1: Step-by-step concise analysis.

Part 2: Separator
######

Part 3: JSON
Output a single valid JSON object. Do not use markdown blocks.
Use the following JSON structure:
```json
{{
  "fix_compliance_report": [
    {{
      "hypothesis_id": "<String: Matches C3 ID>",
      "related_cve_id": "<String or Null>",
      "compliance_status": "EXACT_MATCH_FIX | BROKEN_FIX | MISMATCH_FIX | IRRELEVANT | SKIPPED_NO_RAG | OTHER",
      "semantic_relevance": {{
        "is_relevant": <Boolean>,
        "reason": "<String>"
      }},
      "verification_details": {{
        // ... (Include details only if NOT SKIPPED)
        "fix_type": "REPLACEMENT | INSERTION | RELOCATION | OTHER",
        "golden_pattern_description": "<String>",
        "positive_changes_verified": ["<String>"],
        "negative_changes_verified": ["<String>"],
        "ordering_scope_verified": <Boolean>,
        "semantic_binding_verified": <Boolean>,
        "missed_steps": ["<String>"]
      }},
      "reasoning_chain": "<String: e.g., 'Skipped because this is a C1-only physical finding with no historical fix reference.'>"
    }}
  ]
}}
```


# DATA INPUT
## 1. Target Function
Code Snippet:
'''
{add_line_numbers(code_snippet)}
'''

## 2. Retrieved Knowledge
Vulnerability Knowledge:
In a similar code scenario, the following vulnerability knowledge have been found:
'''
{json.dumps(cve_knowledge, indent=4)}
'''

## 3. Attack Hypothesis List (From C3)
'''
{json.dumps(vul_threat_synthesize, indent=4)}
'''
"""


def c6_generate_logic_gate(code_snippet, vul_threat_synthesize, llm_direct_defense, vul_analysis_rag_blue):
    return rf"""
# Role Definition
You are the Chief Security Adjudicator (The Logic Gate).
Your inputs are the Attack Hypotheses (Demand), Defense Reports (Supply), and the Raw Target Code.
You do NOT need to look for new bugs and invent new fixes. Your goal is to make the final SAFE / VULNERABLE decision by auditing evidence and balancing Demand vs. Supply.

# THEORETICAL CONTEXT: Supply-Demand Gap Analysis & Evidence Audit
You operate under the Constraint Satisfaction & Functional Equivalence Framework (CS-FEF).

1.  The Master Equation: $\text{{Safety}} \iff \text{{Demand}} \subseteq (\text{{Historical Supply}} \cup \text{{Generic Supply}} \cup \text{{Contextual Supply}})$.
2.  The Audit Principle (Trust but Verify):
    *   Valid evidence MUST physically exist in the Raw Target Code and must be Active (not commented out).
3.  The Precedence of Evidence:
    *   Verified Fix >= Hypothesis: A physically verified defense overrides the threat.
    
- Use Raw Target Code together with the supplied attack and fix knowledge to evaluate the supplied hypotheses. Priorities, categories and status labels are supporting information, not automatic verdicts.
- Require a concrete failure mechanism linked to the target. Do not invent unknown function behavior, caller guarantees or additional bugs. Missing defense evidence alone does not establish a vulnerability.
- Accept functionally equivalent defenses when they cover the relevant object, failure condition and paths. Partial protection or repair intent is insufficient; a missing or mismatched historical fix alone does not prove vulnerability.
- Return VULNERABLE when the available evidence supports a vulnerability that remains unmitigated; otherwise return SAFE. Briefly explain the decisive evidence or evidence gap, without presenting unknown context as a proven safety guarantee.

Output as following format.
# OUTPUT FORMAT (JSON)
Output in 3 parts.

Part 1: Step-by-step concise analysis.

Part 2: Separator
######

Part 3: JSON
Output a single valid JSON object. Do not use markdown blocks.
Use the following JSON structure:
```json
{{
  "final_verdict": "SAFE | VULNERABLE",
  "final_adjudication": {{
    "confidence_score": "HIGH | MEDIUM | LOW",
    "executive_summary": "<String: Verdict summary. e.g., If evidence was rejected in Step 1, Explicitly state: 'C5 claimed a fix, but the code does not exist in the target code (Hallucination detected).'>",
    "hypothesis_results": [
      {{
        "hypothesis_id": "<String>",
        "priority": "PRIMARY | SECONDARY | LOW",
        "status": "MITIGATED | UNMITIGATED",
        "winning_evidence": "HISTORICAL_GOLDEN_PATTERN | GENERIC_LOGIC_DEFENSE | PARTIAL_FIX_INTENT | NONE",
        "audit_result": "PASSED | FAILED_HALLUCINATION | FAILED_DEAD_CODE | OTHER",
        "reasoning_chain": "<String>"
      }}
    ],
    "secondary_warnings": [
      {{
        "hypothesis_id": "<String>",
        "description": "<String: Unmitigated secondary threat description>",
        "impact": "NON_BLOCKING"
      }}
    ]
  }}
}}
```


# DATA INPUT
## 1. Security Demands (Attack Hypotheses From C3 Synthesizer)
'''
{json.dumps(vul_threat_synthesize, indent=4)}
'''

## 2. Supply A: Historical Fixes (From C5 Matcher)
'''
{json.dumps(vul_analysis_rag_blue, indent=4)}
'''

## 3. Supply B: Generic Defenses (From C4 Defender)
'''
{json.dumps(llm_direct_defense, indent=4)}
'''

## 4. Raw Target Code (Ground Truth)
'''
{add_line_numbers(code_snippet)}
'''
"""


def json_repair(llm_response):
    repairer = JsonRepair()
    fixed_json = repairer.repair(llm_response)
    result = {}
    try:
        result = json.loads(fixed_json)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", fixed_json, re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                result = json.loads(json_str)
            except:
                print(f"JSON repair fails.")
    return result


def parse_init_vul_llm_response(raw_response):
    # separator = "######"
    separator = "###"
    if separator in raw_response:
        content = raw_response[raw_response.rfind(separator):]
        json_part = content.strip("#").strip()
    else:
        raise Exception("No separator in llm_response, retry! ")

    result = json_repair(json_part)
    return result


def generate_text_with_parser(llm_client_, prompt, args, mark="", rebuilt_response=GLOBAL_REBUILT_RESPONSE, parser=None):
    prompt_output = None
    prompt_dict = llm_client.generate_simple_prompt(prompt)
    rebuilt_response = rebuilt_response
    for attempt in range(args.retry_times):
        try:
            prompt_output, usage = llm_client_.generate_text(prompt_dict, args.model_settings, rebuilt_response=rebuilt_response, return_usage_flag=True)
            if prompt_output is None:
                raise Exception("Call LLM Failed")
            if parser:
                parser(prompt_output)
            return prompt_output, usage
        except Exception as e:
            if attempt == 0:
                rebuilt_response = True
            else:
                rebuilt_response = False   
                temp_prompt = "\nMake the reasoning concise and the output conform to the format(Specifically, a standalone ###### separator before JSON object)."
                prompt_dict[-1]["content"] = prompt_dict[-1]["content"] + temp_prompt
            if attempt == args.retry_times - 1:
                raise e
            print(f"Failed to get {mark}, attempt {attempt + 1}: {str(e)}")
            time.sleep(1)

def add_token(key_, usage):
    with counter_lock:
        token_counter[key_]["prompt_tokens"]+=usage.prompt_tokens
        token_counter[key_]["completion_tokens"]+=usage.completion_tokens
        token_counter[key_]["total_tokens"]+=usage.total_tokens
        token_counter[key_]["counter"]+=1
        token_counter[key_]["elapsed_seconds"]+=usage.elapsed_seconds
         

def init_vul_analysis_llm(code, args, details=None):
    init_analysis_prompt = c1_generate_init_vul_analysis_llm(code)
    all_vul_output, usage = generate_text_with_parser(LLM_CLIENT, init_analysis_prompt, args, mark="c1_generate_init_vul_analysis_llm", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c1", usage)
    if isinstance(details, list):
        details.append({"role": "user", "content": init_analysis_prompt})
        details.append({"role": "assistant", "content": all_vul_output})

    return all_vul_output_json


def init_vul_analysis_rag_red(code, vul_knowledge, args, details=None):
    init_analysis_all_vul_prompt = c2_generate_init_vul_analysis_rag_red(code, vul_knowledge)
    all_vul_output, usage = generate_text_with_parser(LLM_CLIENT, init_analysis_all_vul_prompt, args, mark="c2_generate_init_vul_analysis_rag_red", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c2", usage)

    if isinstance(details, list):
        details[-2] = {"role": "user", "content": init_analysis_all_vul_prompt}
        details[-1] = {"role": "assistant", "content": all_vul_output}

    return all_vul_output_json


def init_vul_threat_synthesizer(code, llm_direct_analysis, vul_analysis_rag_red, args, details=None):
    init_analysis_all_vul_prompt = c3_generate_threat_synthesizer(code, llm_direct_analysis, vul_analysis_rag_red)
    all_vul_output, usage =  generate_text_with_parser(LLM_CLIENT, init_analysis_all_vul_prompt, args, mark="c3_generate_threat_synthesizer", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c3", usage)
    
    if isinstance(details, list):
        details.append({"role": "user", "content": init_analysis_all_vul_prompt})
        details.append({"role": "assistant", "content": all_vul_output})

    return all_vul_output_json


def init_vul_defense_llm(code, vul_threat_synthesize, args, details=None):
    init_analysis_prompt = c4_generate_init_vul_defense_llm(code, vul_threat_synthesize)
    all_vul_output, usage = generate_text_with_parser(LLM_CLIENT, init_analysis_prompt, args, mark="c4_generate_init_vul_defense_llm", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c4", usage)

    if isinstance(details, list):
        details.append({"role": "user", "content": init_analysis_prompt})
        details.append({"role": "assistant", "content": all_vul_output})

    return all_vul_output_json


def init_vul_analysis_rag_blue(code, vul_knowledge, vul_threat_synthesize, args, details=None):
    init_analysis_all_vul_prompt = c5_generate_init_vul_analysis_rag_blue(code, vul_knowledge, vul_threat_synthesize)
    all_vul_output, usage = generate_text_with_parser(LLM_CLIENT, init_analysis_all_vul_prompt, args, mark="c5_generate_init_vul_analysis_rag_blue", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c5", usage)

    if isinstance(details, list):
        details.append({"role": "user", "content": init_analysis_all_vul_prompt})
        details.append({"role": "assistant", "content": all_vul_output})

    return all_vul_output_json


def logic_gage(code, vul_threat_synthesize, llm_direct_defense, vul_analysis_rag_blue, args, details=None):
    direct_detect_prompt = c6_generate_logic_gate(code, vul_threat_synthesize, llm_direct_defense, vul_analysis_rag_blue)
    all_vul_output, usage = generate_text_with_parser(LLM_CLIENT, direct_detect_prompt, args, mark="c6_generate_logic_gate", parser=parse_init_vul_llm_response)
    all_vul_output_json = parse_init_vul_llm_response(all_vul_output)
    add_token("c6", usage)
    
    if isinstance(details, list):
        details.append({"role": "user", "content": direct_detect_prompt})
        details.append({"role": "assistant", "content": all_vul_output})

    return all_vul_output_json


def _format_return(code, purpose, function, detect_result, final_val, details, log_msg, vul_knowledge={}):
    if isinstance(details, list):
        details.append("* SUMMARY * \n")
        details.append({"role": "user", "content": "detect_result"})
        details.append({"role": "assistant", "content": log_msg})
    return {
        "code_snippet": code,
        "purpose": purpose,
        "function": function,
        "detect_result": detect_result,
        "final_result": final_val
    }, vul_knowledge # Return empty knowledge for fallback cases


def generate_text(llm_client_, prompt, args, mark="", rebuilt_response=False):
    prompt_output = None
    rebuilt_response = rebuilt_response
    for attempt in range(args.retry_times):
        try:
            prompt_dict = llm_client.generate_simple_prompt(prompt)
            prompt_output = llm_client_.generate_text(prompt_dict, args.model_settings, rebuilt_response)
            return prompt_output
        except Exception as e:
            rebuilt_response = True
            if attempt == args.retry_times - 1:
                raise e
            print(f"Failed to get {mark}, attempt {attempt + 1}: {str(e)}")
            time.sleep(1)
    

def detect_code(args, code, details=None, item_id=None):
    global LLM_CLIENT
    global SUMMARY_LLM_CLIENT
    item_id = str(item_id)

    purpose_prompt, function_prompt = generate_extraction_prompt(code)
    purpose_output = generate_text(SUMMARY_LLM_CLIENT, purpose_prompt, args, mark="Purpose")
    assert purpose_output is not None, "Purpose output is None"
    purpose = llm_client.extract_LLM_response_by_prefix(purpose_output, "Function purpose:")

    function_output = generate_text(SUMMARY_LLM_CLIENT, function_prompt, args, mark="Function")
    assert function_output is not None, "Function output is None"
    function = llm_client.extract_LLM_response_by_prefix(function_output, "The functions of the code snippet are:")

    knowledge_list = retrieve_knowledge_by_cve(args, code, purpose, function)
    
    detect_result = []

    llm_direct_analysis_c1 = init_vul_analysis_llm(code, args, details=details)

    rag_match_found = False  # Flag to track if found a "High Confidence RAG Match"

    vul_analysis_rag_c2 = []
    vul_knowledge = []
    details.append([])
    details.append([])
    for vul_knowledge in knowledge_list:
        c2_vul_knowledge = {'cve_id': vul_knowledge.get('cve_id', "N/A"), 'vulnerability_behavior': vul_knowledge.get('vulnerability_behavior', 'N/A'), 'hazard_knowledge': vul_knowledge.get('formal_verification', {'c2_hazard_data':{}, 'c5_fix_data':{}}).get('c2_hazard_data', 'N/A')}
        vul_analysis_rag_c2 = init_vul_analysis_rag_red(code, c2_vul_knowledge, args, details=details)
        not_relevance = vul_analysis_rag_c2.get("retrieved_knowledge_relevance_status", "IRRELEVANT").upper()
        if  "IRRELEVANT" in not_relevance:
            continue

        rag_match_found = True  # If we are here, RAG is relevant.

        vul_threat_synthesize_c3 = init_vul_threat_synthesizer(code, llm_direct_analysis_c1, vul_analysis_rag_c2, args, details)

        llm_direct_defense_c4 = init_vul_defense_llm(code, vul_threat_synthesize_c3, args, details=details)

        c5_vul_knowledge = {'cve_id': vul_knowledge.get('cve_id', "N/A"), 'solution_behavior': vul_knowledge.get('solution_behavior', 'N/A'), 'fix_knowledge': vul_knowledge.get('formal_verification', {'c2_hazard_data':{}, 'c5_fix_data':{}}).get('c5_fix_data', 'N/A')}
        vul_analysis_rag_blue_c5 = init_vul_analysis_rag_blue(code, c5_vul_knowledge, vul_threat_synthesize_c3, args, details=details)
        sol_result_list = []
        for h_ in vul_analysis_rag_blue_c5.get("fix_compliance_report", []):
            compliance_status = h_.get('compliance_status', 'N/A')
            if compliance_status.upper() in ['EXACT_MATCH', 'EXACT_MATCH_FIX']:
                sol_result_list.append(True)
            else:
                sol_result_list.append(False)
        sol_result = int(any(sol_result_list))

        logic_gage_c6 = logic_gage(code, vul_threat_synthesize_c3, llm_direct_defense_c4, vul_analysis_rag_blue_c5, args, details=details)
        result = logic_gage_c6.get("final_verdict", "SAFE")
        result = str(result.strip()).upper()
        if "VULNERABLE" in result.upper():
            vul_result = 1
        else:
            vul_result = 0

        result = {
            "mode": "RAG_ENHANCED",
            "vul_knowledge": vul_knowledge,
            "vul_output": logic_gage_c6,
            "sol_output": vul_analysis_rag_blue_c5
        }
        detect_result.append(result)

        if vul_result == 1 and sol_result == 0:
            return _format_return(code, purpose, function, detect_result, 1, details, "VULNERABLE (RAG Match)", vul_knowledge)
        elif sol_result == 1 and args.early_return:  # Safe confirmed by RAG Fix (Exact Match)
            return _format_return(code, purpose, function, detect_result, 0, details, "SAFE (RAG Fix)", vul_knowledge)
        else:
            continue

    # print("Entering Logic-Only Fallback Mode...")
    if isinstance(details, list):
        details.append({"role": "user", "content": "Entering Logic-Only Fallback Mode..."})
        details.append({"role": "assistant", "content": str(llm_direct_analysis_c1)})

    # Empty C2 & C5 for the fallback run
    empty_c2 = {"rag_analysis": []}
    if isinstance(details, list):
        details.append({"role": "user", "content": "Entering Logic-Only Fallback Mode..."})
        details.append({"role": "assistant", "content": str(empty_c2)})

    empty_c5 = {"fix_compliance_report": []}

    # Run C3 again (C1 only)
    c3_fallback = init_vul_threat_synthesizer(code, llm_direct_analysis_c1, empty_c2, args, details)

    # If C3 finds nothing even from C1, we are truly Safe.
    if not c3_fallback.get("attack_hypotheses"):
        return _format_return(code, purpose, function, detect_result, 0, details, "SAFE (No Threats)")

    # Run C4 (Generic Defense) against C1 threats
    c4_fallback = init_vul_defense_llm(code, c3_fallback, args, details=details)

    if isinstance(details, list):
        details.append({"role": "user", "content": "Entering Logic-Only Fallback Mode..."})
        details.append({"role": "assistant", "content": str(empty_c5)})

    # Run C6 (Logic Gate)
    c6_fallback = logic_gage(code, c3_fallback, c4_fallback, empty_c5, args, details=details)

    fallback_verdict = str(c6_fallback.get("final_verdict", "SAFE").strip()).upper()

    detect_result.append({
        "mode": "LOGIC_FALLBACK",
        "vul_output": c6_fallback
    })

    if "VULNERABLE" in fallback_verdict:
        return _format_return(code, purpose, function, detect_result, 1, details, "VULNERABLE (Physical Logic)")
    else:
        if rag_match_found:
            msg = "SAFE (RAG Verified + Generic Defense)"
        else:
            msg = "SAFE (Generic Defense - No RAG Match)"
        return _format_return(code, purpose, function, detect_result, 0, details, msg)


def detect_sample(args, item, output_data):
    try:
        code_before = item["code_before_change"]
        code_after = item["code_after_change"]

        details = []
        details.append("detect_code(args, code_before, details) \n")

        detect_result_before, history_knowledge = detect_code(args, code_before, details, item_id=item["id"])
        code_before_history_knowledge = history_knowledge
        detect_result_before.update({
            "id": item["id"],
            "cve_id": item["cve_id"],
            "code_snippet": code_before,
            "detection_model": args.model_name,
            "summary_model": args.summary_model_name,
            "model_settings": args.model_settings,
        })
        
        details.append("\n\n\n")
        details.append("detect_code(args, code_after, details) \n")

        detect_result_after, history_knowledge = detect_code(args, code_after, details, item_id=item["id"])
        detect_result_after.update({
            "id": item["id"],
            "cve_id": item["cve_id"],
            "code_snippet": code_after,
            "detection_model": args.model_name,
            "summary_model": args.summary_model_name,
            "model_settings": args.model_settings,
        })

        details.append("\n\n\n")
        details.append("end summary \n")
        details.append(f"code_before:\n\n{code_before}")
        details.append(f"history_knowledge:\n\n{code_before_history_knowledge}")
        details.append(f"detect_result_before:{detect_result_before["final_result"]}")
        details.append(f"code_after:\n\n{code_after}")
        details.append(f"history_knowledge:\n\n{history_knowledge}")
        details.append(f"detect_result_after:{detect_result_after["final_result"]}")
        
        with output_lock:
            output_data.append({
                "id": item["id"],
                "detect_result_before": detect_result_before,
                "detect_result_after": detect_result_after,
                # "details": details
            })
            with file_lock:
                with open(f"output/{trail_name}/{args.output_file_name}", "w", encoding="utf8") as f:
                    json.dump(output_data, f, indent=4)
    except Exception as e:
        print(f"Error processing item {item['id']}: {str(e)}")


def process_item(args, item, output_data, resume_set):
    if item["id"] in resume_set:
        return
    detect_sample(args, item, output_data)


def get_percent_data(data_to_process, percent=0.2):
    total_len = len(data_to_process)
    item_index = list(range(total_len))
    random.seed(42)
    random.shuffle(item_index)
    aim_len = int(total_len * percent)
    aim_data = [data_to_process[i] for i in item_index[:aim_len]]
    return aim_data


def detect_pipeline(args):
    global LLM_CLIENT, SUMMARY_LLM_CLIENT
    global GLOBAL_PURPOSE_RETRIEVER, GLOBAL_FUNCTION_RETRIEVER, GLOBAL_CODE_RETRIEVER, GLOBAL_CVE_KNOWLEDGE_DICT

    LLM_CLIENT = llm_client.get_llm_client(args.model_name)
    SUMMARY_LLM_CLIENT = LLM_CLIENT
    print("Model Name:")
    print(LLM_CLIENT.model_name)
    print("Summary Model Name:")
    print(SUMMARY_LLM_CLIENT.model_name)

    print("Start Loading Knowledge")
    start_time = time.time()
    # --- Load and initialize global knowledge base and retrievers once ---
    with open(f"{program_path}/output/aug_knowledge/{args.knowledge_file_name}", "r", encoding="utf8") as f:
        knowledge_data = json.load(f)

    GLOBAL_CVE_KNOWLEDGE_DICT = {}
    for item in knowledge_data:
        if item["CVE_id"] not in GLOBAL_CVE_KNOWLEDGE_DICT:
            GLOBAL_CVE_KNOWLEDGE_DICT[item["CVE_id"]] = []
        GLOBAL_CVE_KNOWLEDGE_DICT[item["CVE_id"]].append(item)

    purpose_list = [item["purpose"] for item in knowledge_data]
    function_list = [item["function"] for item in knowledge_data]
    code_list = [item["code_before_change"] for item in knowledge_data]

    GLOBAL_PURPOSE_RETRIEVER = bm25_retriever.BM25Retriever()
    GLOBAL_PURPOSE_RETRIEVER.set_corpus(purpose_list)

    GLOBAL_FUNCTION_RETRIEVER = bm25_retriever.BM25Retriever()
    GLOBAL_FUNCTION_RETRIEVER.set_corpus(function_list)

    GLOBAL_CODE_RETRIEVER = bm25_retriever.BM25Retriever()
    GLOBAL_CODE_RETRIEVER.set_corpus(code_list)
    end_time = time.time()
    print(f"Loading Knowledge Time: {end_time - start_time} sec")
    # ----------------------------------------

    resume_set = set()
    output_data = []

    if args.resume:
        if os.path.exists(f"output/{trail_name}/{args.output_file_name}"):
            with open(f"output/{trail_name}/{args.output_file_name}", "r", encoding="utf8") as f:
                output_data = json.load(f)
                resume_set = set([item["id"] for item in output_data])

    with open(f"data/test/{args.input_file_name}", "r", encoding="utf8") as f:
        data = json.load(f)

    # Filter out already processed data
    data_to_process = [item for item in data if item["id"] not in resume_set]
    total_items = len(data_to_process)

    print(f"Total tasks: {total_items}")
    print(f"Processed tasks: {len(resume_set)}")
    print(f"Tasks to process: {total_items-len(resume_set)}")

    if total_items < args.thread_pool_size:
        workers = total_items+1
    else:
        workers = args.thread_pool_size

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        for item in data_to_process:
            future = executor.submit(process_item, args, item, output_data, resume_set)
            futures.append(future)
        
        with tqdm(total=total_items, desc="Processing progress", unit="task") as pbar:
            for future in as_completed(futures):
                try:
                    future.result()
                    pbar.update(1)
                except Exception as e:
                    print(f"\nTask failed: {str(e)}")
                    pbar.update(1)  


def main(argv=None):
    global token_counter
    token_counter = {
    "c1":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c2":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c3":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c4":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c5":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    "c6":{"prompt_tokens":0, "completion_tokens":0, "total_tokens":0, "counter":0, "elapsed_seconds":0.0},
    }
    args = parse_args(argv)
    detect_pipeline(args)
    for c, stats in token_counter.items():
        counter = stats["counter"]
        stats.update({
            f"avg_{key_}": value / counter if counter else 0
            for key_, value in stats.items()
            if key_ != "counter" and not key_.startswith("avg_")
        })
    match = re.search(r"CWE-\d+", args.input_file_name)
    cwe = match.group()
    token_counter_dir = Path(f"output/{os.environ['TRAIL_NAME']}")/"token_counter"
    token_counter_dir.mkdir(parents=True, exist_ok=True)
    token_counter_file = token_counter_dir/f"{cwe}_token_counter.json"
    token_counter_file.write_text(json.dumps(token_counter, ensure_ascii=False, indent=4), encoding="utf-8")

if __name__ == "__main__":
    main()
