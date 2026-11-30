import os
import re
import json
from pathlib import Path

os.environ["DEEPSEEK_API_KEY"] = "sk-xxx"  # deepseek
model_name = "deepseek-flash"

os.environ["TRAIL_NAME"] = "logivul_ds" 
print(os.environ["TRAIL_NAME"])

from src.logivul import main

test_dir = Path("data/test")
knowledge_dir = Path("output/aug_knowledge5")
output_dir = Path(f"output/{os.environ['TRAIL_NAME']}")
output_dir.mkdir(parents=True, exist_ok=True)

for input_file in sorted(test_dir.glob("*_testset.json")):

    match = re.search(r"CWE-\d+", input_file.name)
    if match is None:
        print(f"Skip invalid file: {input_file}")
        continue

    cwe = match.group()


    knowledge_file = knowledge_dir / f"linux_kernel_{cwe}_knowledge.json"

    output_file = f"linux_kernel_{cwe}_result_{model_name}.json"

    if not knowledge_file.exists():
        print(f"Knowledge file not found: {knowledge_file}")
        continue

    print(f"Processing {cwe}")
    print(f"Input:     {input_file}")
    print(f"Knowledge: {knowledge_file}")
    print(f"Output:    {output_file}")

    main([
        "--input_file_name",
        str(input_file.name),

        "--output_file_name",
        output_file,

        "--knowledge_file_name",
        str(knowledge_file.name),

        "--model_name",
        model_name,

        "--summary_model_name",
        model_name,

        "--retrieval_top_k",
        "10",

        "--thread_pool_size",
        "10",

        "--resume",

        "--model_settings",
        "temperature=0.01",

        "--early_return",  

        "--max_knowledge",
        "3",
    ])

