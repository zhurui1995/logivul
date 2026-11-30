import openai
import os
import re
import json
import time
import csv
import hashlib
import threading
from pathlib import Path
from datetime import datetime, timezone
from openai.types.chat import ChatCompletion

_mock_table_lock = threading.Lock()
_mock_global_lock = threading.Lock()


# _MAX_ITEM_NUM = 300

class MockException(Exception):
    def __init__(
            self,
            sequence,
            cache_key,
            csv_path,
    ):
        self.sequence = sequence
        self.cache_key = cache_key
        self.csv_path = str(csv_path)

        if sequence is None:
            message = (
                "LLM cache miss. "
                "Prompt already exists in mock CSV: "
                f"{self.csv_path}"
            )
        else:
            message = (
                "LLM cache miss. "
                f"Prompt #{sequence} has been recorded in: "
                f"{self.csv_path}"
            )

        super().__init__(message)


class BaseLLMClient:
    def __init__(
            self,
            model_name,
            provider_name,
            base_url,
            api_key,
            cache_dir="./cache/llm_cache",
            use_cache=True,
    ):
        self.model_name = model_name
        self.provider_name = provider_name
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key
        )
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir)

        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_extra_kwargs(self):
        """Provider 特有的请求参数。"""
        return {}

    def _build_request_data(self, prompt, model_settings):
        return {
            "provider": self.provider_name,
            "model_name": self.model_name,
            "prompt": prompt,
            "model_settings": model_settings,
            "extra_kwargs": self.get_extra_kwargs(),
        }

    def _build_cache_key(self, request_data):
        request_json = json.dumps(
            request_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(request_json.encode("utf-8")).hexdigest()

    def _safe_name(self, name):
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)

    def _get_cache_path(self, cache_key):
        return self.cache_dir / self._safe_name(self.provider_name) / self._safe_name(self.model_name) / f"{cache_key}.json"

    def _load_cache(self, cache_path):
        if not cache_path.exists():
            return None

        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            return ChatCompletion.model_validate(cache_data["response"])
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None


    def _load_cache_elapsed_seconds(self, cache_path):
        if not cache_path.exists():
            return None

        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
            return cache_data["timing"]["elapsed_seconds"]
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None


    def _save_cache(
            self,
            cache_path,
            request_data,
            response,
            started_at,
            finished_at,
            elapsed_seconds,
    ):
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        cache_data = {
            "request": request_data,
            "response": response.model_dump(mode="json"),
            "timing": {
                "started_at": started_at,
                "finished_at": finished_at,
                "elapsed_seconds": elapsed_seconds,
            },
        }

        temp_path = cache_path.with_suffix(".tmp")

        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, ensure_ascii=False, indent=2, default=str, )

        temp_path.replace(cache_path)

    def generate_text(self, prompt, model_settings=None, rebuilt_response=False, return_usage_flag=False):
        if model_settings is None:
            model_settings = {}

        request_data = self._build_request_data(
            prompt,
            model_settings,
        )
        cache_key = self._build_cache_key(request_data)
        cache_path = self._get_cache_path(cache_key)

        response = None
        elapsed_seconds = None

        if self.use_cache and not rebuilt_response:
            response = self._load_cache(cache_path)
            elapsed_seconds = self._load_cache_elapsed_seconds(cache_path)

        if response is None:
            started_at = datetime.now(timezone.utc).isoformat()
            start_time = time.perf_counter()

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=prompt,
                **self.get_extra_kwargs(),
                **model_settings,
            )

            elapsed_seconds = time.perf_counter() - start_time
            finished_at = datetime.now(timezone.utc).isoformat()

            if self.use_cache:
                self._save_cache(
                    cache_path=cache_path,
                    request_data=request_data,
                    response=response,
                    started_at=started_at,
                    finished_at=finished_at,
                    elapsed_seconds=elapsed_seconds,
                )

        message = response.choices[0].message
        response_content = message.content or ""

        thinking_content = getattr(message, "reasoning_content", "")

        if thinking_content:
            response_content = "<think>\n" + thinking_content + "\n</think>\n\n" + response_content

        if return_usage_flag:
            usage = response.usage
            if elapsed_seconds:
                usage.elapsed_seconds = elapsed_seconds
            return response_content, usage

        return response_content


class MockClient:
    def __init__(
            self,
            client: BaseLLMClient,
            mock_dir="./cache/llm_mock",
    ):
        self.client = client
        self.mock_dir = Path(mock_dir) / self.client._safe_name(self.client.provider_name) / self.client._safe_name(self.client.model_name)
        self.mock_dir.mkdir(parents=True, exist_ok=True)
        self.mock_csv_path = self.mock_dir / "requests.csv"
        self.metadata_path = self.mock_dir / "metadata.json"
        self._existing_prompts = set()
        self._next_sequence = 1
        self._load_existing_requests()

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _serialize_prompt(self, prompt):
        return json.dumps(
            prompt,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    def _build_metadata(self, request_data):
        return {
            "provider": request_data["provider"],
            "model_name": request_data["model_name"],
            "real_model_name": getattr(
                self.client,
                "real_model_name",
                self.client.model_name,
            ),
            "model_settings": request_data["model_settings"],
            "extra_kwargs": request_data["extra_kwargs"],
        }

    def _load_existing_requests(self):
        if not self.mock_csv_path.exists():
            return
        with _mock_table_lock:
            with open(self.mock_csv_path, "r", encoding="utf-8-sig", newline="", ) as f:
                reader = csv.DictReader(f)
                max_sequence = 0
                for row in reader:
                    prompt_text = row.get("prompt")
                    if prompt_text:
                        try:
                            prompt = json.loads(prompt_text)
                            prompt_json = self._serialize_prompt(prompt)
                            self._existing_prompts.add(prompt_json)
                        except (json.JSONDecodeError, TypeError):
                            pass
                    try:
                        sequence = int(row.get("序号", 0))
                        max_sequence = max(max_sequence, sequence)
                    except (TypeError, ValueError):
                        pass
                self._next_sequence = max_sequence + 1

    def _ensure_metadata(self, metadata):
        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                existing_metadata = json.load(f)
            if existing_metadata != metadata:
                raise ValueError(
                    f"Mock metadata mismatch: {self.metadata_path}. "
                    "The same CSV cannot contain requests with different model settings."
                )
            return
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.metadata_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        temp_path.replace(self.metadata_path)

    def _append_mock_request(self, prompt, metadata):
        prompt_json = self._serialize_prompt(prompt)
        with _mock_table_lock:
            self.mock_dir.mkdir(parents=True, exist_ok=True)
            self._ensure_metadata(metadata)

            if prompt_json in self._existing_prompts:
                return None

            sequence = self._next_sequence
            file_exists = self.mock_csv_path.exists() and self.mock_csv_path.stat().st_size > 0

            with open(self.mock_csv_path, "a", encoding="utf-8", newline="", ) as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "序号",
                        "prompt",
                        "llm_answer",
                    ])
                writer.writerow([
                    sequence,
                    prompt_json,
                    "",
                ])

            self._existing_prompts.add(prompt_json)
            self._next_sequence += 1
            return sequence

    def generate_text(self, prompt, model_settings=None, rebuilt_response=False):
        if model_settings is None:
            model_settings = {}

        request_data = self.client._build_request_data(
            prompt,
            model_settings,
        )
        cache_key = self.client._build_cache_key(request_data)
        cache_path = self.client._get_cache_path(cache_key)

        response = None
        if self.client.use_cache and not rebuilt_response:
            response = self.client._load_cache(cache_path)

        if response is not None:
            # print("HIT CACHE ")
            message = response.choices[0].message
            response_content = message.content or ""
            thinking_content = getattr(message, "reasoning_content", "")

            if thinking_content:
                response_content = "<think>\n" + thinking_content + "\n</think>\n\n" + response_content

            return response_content

        with _mock_global_lock:
            metadata = self._build_metadata(request_data)
            sequence = self._append_mock_request(
                prompt=prompt,
                metadata=metadata,
            )

            # if self._next_sequence > _MAX_ITEM_NUM:
            #     raise SystemExit(1)

            raise MockException(
                sequence=sequence,
                cache_key=cache_key,
                csv_path=self.mock_csv_path.stem,
            )


class DeepseekClient(BaseLLMClient):
    def __init__(
            self,
            model_name,
            cache_dir="./cache/llm_cache",
            use_cache=True,
    ):
        super().__init__(
            model_name=model_name,
            provider_name="deepseek",
            base_url="https://api.deepseek.com",
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    def get_extra_kwargs(self):
        return {
            "extra_body": {
                "thinking": {
                    "type": "disabled"
                }
            }
        }


class OpenaiClient(BaseLLMClient):
    def __init__(
            self,
            model_name,
            cache_dir="./cache/llm_cache",
            use_cache=True,
    ):
        super().__init__(
            model_name=model_name,
            provider_name="openai",
            base_url="https://api.poixe.com/v1",
            api_key=os.environ.get("OPENAI_API_KEY"),
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    def get_extra_kwargs(self):
        return {
            "reasoning_effort": "none",
            "timeout": 300.0,
        }
        # return {
        #     "extra_body": {
        #         "thinking": {
        #             "type": "disabled"
        #         }
        #     }
        # }


class QwenClient(BaseLLMClient):
    def __init__(
            self,
            model_name,
            cache_dir="./cache/llm_cache",
            use_cache=True,
    ):
        super().__init__(
            model_name=model_name,
            provider_name="qwen",
            # base_url="https://api.siliconflow.cn/v1",
            base_url="https://llm-s31mugzp3b183bhs.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    def get_extra_kwargs(self):
        return {
            "extra_body": {
                "thinking": {
                    "type": "disabled"
                }
            }
        }


class ClaudeClient(BaseLLMClient):
    def __init__(
            self,
            model_name,
            cache_dir="./cache/llm_cache",
            use_cache=True,
    ):
        super().__init__(
            model_name=model_name,
            provider_name="claude",
            base_url="https://api.poixe.com/v1",
            api_key=os.environ.get("OPENAI_API_KEY"),
            cache_dir=cache_dir,
            use_cache=use_cache,
        )


def get_llm_client(
        llm_name,
        cache_dir="./cache/llm_cache",
        use_cache=True,
):
    if llm_name.startswith("mock-"):
        real_llm_name = llm_name[len("mock-"):]
        if not real_llm_name:
            raise ValueError(f"Invalid mock LLM name: {llm_name}")
        real_client = get_llm_client(
            real_llm_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
        real_client.real_model_name = real_client.model_name
        real_client.model_name = llm_name
        return MockClient(real_client, mock_dir=cache_dir)

    if "deepseek" in llm_name:
        return DeepseekClient(
            llm_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    if "qwen" in llm_name.lower():
        return QwenClient(
            llm_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    if "claude" in llm_name:
        return ClaudeClient(
            llm_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    if "openai" in llm_name or "gpt" in llm_name or "o1" in llm_name or "o3" in llm_name:
        if "openai" in llm_name:
            llm_name = llm_name.replace("openai-", "")
        return OpenaiClient(
            llm_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    raise ValueError(f"Unsupported LLM: {llm_name}")


def push_prompt(prompt: list, role: str, content: str):
    prompt.append({
        "role": role,
        "content": content
    })
    return prompt


def remove_thinking(text: str):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL, ).strip()


def generate_simple_prompt(prompt: str):
    return [{
        "role": "user",
        "content": prompt
    }]


def parse_kv_string_to_dict(
        key_value_string: str,
        arg_sep: str = ";",
        kv_sep: str = "=",
) -> dict:
    if not key_value_string:
        return {}

    key_value_dict = {}

    for key_value in key_value_string.split(arg_sep):
        try:
            key, value_str = key_value.split(kv_sep, 1)
        except ValueError:
            print(f"Skipping invalid key-value pair: {key_value}")
            continue

        key = key.strip()
        value_str = value_str.strip()

        try:
            value = int(value_str)
        except ValueError:
            try:
                value = float(value_str)
            except ValueError:
                if value_str.lower() == "true":
                    value = True
                elif value_str.lower() == "false":
                    value = False
                else:
                    value = value_str

        key_value_dict[key] = value

    return key_value_dict


def extract_LLM_response_by_prefix(
        response: str,
        prefix: str,
) -> str:
    if prefix in response:
        return response.split(prefix, 1)[1].strip()

    return response.strip()

