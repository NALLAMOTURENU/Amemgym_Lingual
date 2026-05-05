import time,re
from openai import OpenAI
from loguru import logger
from backoff import on_exception, expo

from vllm import LLM, SamplingParams

def clean_json_response(text: str) -> str:
    text = text.strip()

    # Remove markdown code fences: ```json ... ``` or ``` ... ```
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    return text.strip()
@on_exception(expo, Exception, max_tries=2)
def call_vllm(messages, llm_config, json=False, return_token_usage=False):
    """
    vLLM offline version.
    This function loads/caches a local vLLM model and calls it directly,
    without OpenAI API / base_url / api_key.

    Expected llm_config example:
    {
        "llm_model": "/path/to/Llama-3.1-8B-Instruct",
        "temperature": 0.0,
        "max_tokens": 512,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.9,
        "dtype": "auto",
        "extra_params": {
            "top_p": 0.95
        }
    }
    """

    if not hasattr(call_llm, "models"):
        call_llm.models = {}

    start_time = time.time()

    try:
        model_name_or_path = llm_config["llm_model"]

        # Cache vLLM model so it is not reloaded every call
        if model_name_or_path not in call_llm.models:
            call_llm.models[model_name_or_path] = LLM(
                model=model_name_or_path,
                tokenizer=llm_config.get("tokenizer", model_name_or_path),
                tensor_parallel_size=llm_config.get("tensor_parallel_size", 1),
                gpu_memory_utilization=llm_config.get("gpu_memory_utilization", 0.9),
                dtype=llm_config.get("dtype", "auto"),
                trust_remote_code=llm_config.get("trust_remote_code", True),
                max_model_len=llm_config.get("max_model_len", None),
                
            )

        llm = call_llm.models[model_name_or_path]
        tokenizer = llm.get_tokenizer()

        # Convert chat messages into model-specific chat prompt
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        extra_params = llm_config.get("extra_params", {})

        sampling_params_kwargs = {
            "temperature": llm_config.get("temperature", 0.0),
            "max_tokens": llm_config.get("max_tokens", 512),
            **extra_params,
        }

        # A simple JSON mode approximation.
        # vLLM offline mode does not use OpenAI response_format directly.
        # You can either prompt the model to output JSON, or use guided decoding
        # if your vLLM version supports it.
        if json:
            sampling_params_kwargs.setdefault("stop", [])
            if "stop" not in sampling_params_kwargs:
                sampling_params_kwargs["stop"] = []

        sampling_params = SamplingParams(**sampling_params_kwargs)

        outputs = llm.generate(
            prompts=[prompt],
            sampling_params=sampling_params
        )

        output = outputs[0]
        generated_text = output.outputs[0].text

        time_elapsed = time.time() - start_time

        # Token usage approximation from vLLM output
        prompt_tokens = len(output.prompt_token_ids) if output.prompt_token_ids is not None else None
        completion_tokens = len(output.outputs[0].token_ids)
        total_tokens = (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None
            else None
        )

        logger.trace(
            f"Call llm finished. Model: {llm_config['llm_model']}, "
            f"Time elapsed: {time_elapsed} seconds. "
            f"Number of tokens prompt/completion/total: "
            f"{prompt_tokens}/{completion_tokens}/{total_tokens}. "
            f"Source: {llm_config.get('source', 'vllm_local')}"
        )

        logger.trace("Prompt:\n" + messages[-1]["content"])
        logger.trace("Response:\n" + generated_text)

        if return_token_usage:
            return generated_text, {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "time_elapsed": time_elapsed,
            }

        return generated_text

    except Exception as e:
        logger.warning(f"Call LLM Failed: {e}")
        raise e

@on_exception(expo, Exception, max_tries=10)
def call_llm(messages, llm_config, json=False, return_token_usage=False):
    if not hasattr(call_llm, "clients"):
        call_llm.clients = {}
    start_time = time.time()
    try:
        if llm_config["base_url"] not in call_llm.clients:
            call_llm.clients[llm_config["base_url"]] = OpenAI(
                base_url=llm_config["base_url"],
                api_key=llm_config["api_key"]
            )
        client = call_llm.clients[llm_config["base_url"]]
        extra_params = llm_config.get("extra_params", {})
        response = client.chat.completions.create(
            model=llm_config["llm_model"],
            messages=messages,
            temperature=llm_config["temperature"],
            max_tokens=llm_config["max_tokens"],
            response_format={"type": "json_object"} if json else None,
            **extra_params
        )
        time_elapsed = time.time() - start_time
        logger.trace(
            f"Call llm finished. Model: {llm_config['llm_model']}, "
            f"Time elapsed: {time_elapsed} seconds. "
            f"Number of tokens (prompt/completion/total): {response.usage.prompt_tokens}/"
            f"{response.usage.completion_tokens}/{response.usage.total_tokens}. "
            f"Source: {llm_config.get('source', 'unknown')}"
        )
        logger.trace("Prompt:\n" + messages[-1]["content"])
        logger.trace("Response:\n" + response.choices[0].message.content)
        if return_token_usage:
            return response.choices[0].message.content, {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.total_tokens, "time_elapsed": time_elapsed}
        return response.choices[0].message.content
    except Exception as e:
        logger.warning(f"Call LLM Failed: {e}")
        raise e
