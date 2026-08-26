import json
import re
from amemgym.utils import call_llm
from amemgym.utils.prompt_loader import load_prompts
from loguru import logger
from backoff import on_exception, expo


def clean_json_string(raw_str):
    res = re.sub(r',\s*([\]}])', r'\1', raw_str)
    return res.strip()


def sample_initial_state(llm_config, start_date, user_profile, num_total_months, state_schema, lang="en"):
    """
    Sample initial state values for a user's personal state variables based on their current profile.
    Uses strict validation logic from the original version.
    """
    env_prompts = load_prompts("env", lang=lang, escape=False)
    prompt = env_prompts["sample_initial_state_prompt"].format(
        num_total_months=num_total_months,
        start_date=start_date,
        user_profile=user_profile,
        state_schema_json=json.dumps(state_schema, indent=2, ensure_ascii=False),
    )

    messages = [{"role": "user", "content": prompt}]
    response = call_llm(messages, llm_config, json=True)

    try:
        initial_state = json.loads(clean_json_string(response))

        for key, value in initial_state.items():
            if key not in state_schema:
                raise ValueError(f"Invalid state variable: {key}")
            if value not in state_schema[key]:
                raise ValueError(f"Invalid choice '{value}' for state variable '{key}'. Valid choices: {state_schema[key]}")

        for key in state_schema:
            if key not in initial_state:
                raise ValueError(f"Missing state variable: {key}")

        return initial_state

    except (json.JSONDecodeError, ValueError) as e:
        logger.error(f"Error parsing initial state: {e}\nRaw response: {response}")
        raise e


@on_exception(expo, Exception, max_tries=5)
def sample_state_updates(
    llm_config, start_date, user_profile, num_months, current_date, end_date,
    num_changes_per_period, max_changes_per_state,
    state_schema, latest_state, prior_updates, update_cnts,
    remaining_steps=10, total_steps=10, error_hist=(), lang="en"
):
    """
    Sample updates to state variables. Reverted to strict matching for updates.
    """
    current_date_str = current_date.strftime("%Y-%m-%d")
    end_date_str = end_date.strftime("%Y-%m-%d")
    current_step = total_steps - remaining_steps + 1

    env_prompts = load_prompts("env", lang=lang, escape=False)
    prompt = env_prompts["sample_state_updates_prompt"].format(
        num_months=num_months,
        current_step=current_step,
        total_steps=total_steps,
        remaining_steps=remaining_steps,
        current_date_str=current_date_str,
        end_date_str=end_date_str,
        start_date=start_date,
        user_profile=user_profile,
        state_schema_json=json.dumps(state_schema, indent=2, ensure_ascii=False),
        latest_state_json=json.dumps(latest_state, indent=2, ensure_ascii=False),
        prior_updates_json=json.dumps(prior_updates, indent=2, ensure_ascii=False),
        max_changes_per_state=max_changes_per_state,
        update_cnts_json=json.dumps(update_cnts, indent=2, ensure_ascii=False),
        num_changes_per_period=num_changes_per_period,
    )

    messages = [{"role": "user", "content": prompt}]
    if len(error_hist) >= 4:
        raise ValueError("Too many errors encountered, stopping further updates.")
    
    if error_hist:
        error = error_hist[-1]
        messages.extend([
            {"role": "assistant", "content": error["response"]},
            {"role": "user", "content": f"Please try again to fix the error {error['info']} in your response."}
        ])
    
    response = call_llm(messages, llm_config, json=True)

    try:
        error_info = None
        update_info = json.loads(clean_json_string(response))
        updates = update_info["updated"]

        # Check number of changes
        if not (num_changes_per_period - 1 <= len(updates) <= num_changes_per_period + 1):
            error_info = {
                "response": json.dumps(update_info, indent=2, ensure_ascii=False),
                "info": f"Number of changes {len(updates)} not in expected range [{num_changes_per_period - 1}, {num_changes_per_period + 1}]"
            }
            update_info = sample_state_updates(
                llm_config, start_date, user_profile, num_months, current_date, end_date,
                num_changes_per_period, max_changes_per_state,
                state_schema, latest_state, prior_updates, update_cnts,
                remaining_steps, total_steps, error_hist + (error_info,), lang
            )

        # Validate each update
        for state_var, new_value in updates.items():
            if state_var not in state_schema:
                error_info = {
                    "response": json.dumps(update_info, indent=2, ensure_ascii=False),
                    "info": f"Invalid state variable '{state_var}' in updates. Valid state variables: {list(state_schema.keys())}"
                }
            elif new_value not in state_schema[state_var]:
                error_info = {
                    "response": json.dumps(update_info, indent=2, ensure_ascii=False),
                    "info": f"Invalid value '{new_value}' for state variable '{state_var}'. Valid choices: {state_schema[state_var]}"
                }
            elif latest_state[state_var] == new_value:
                error_info = {
                    "response": json.dumps(update_info, indent=2, ensure_ascii=False),
                    "info": f"State variable '{state_var}' is not actually changing from '{new_value}'"
                }
        if error_info:
            return sample_state_updates(
                llm_config, start_date, user_profile, num_months, current_date, end_date,
                num_changes_per_period, max_changes_per_state,
                state_schema, latest_state, prior_updates, update_cnts,
                remaining_steps, total_steps, error_hist + (error_info,), lang
            )

        update_info["period_end"] = end_date_str
        update_info["period_start"] = current_date_str
        return update_info

    except (json.JSONDecodeError, ValueError) as e:
        logger.error(f"Error parsing state updates: {e}\nRaw response: {response}")
        raise e


@on_exception(expo, Exception, max_tries=5)
def elaborate_state_updates(
    llm_config, start_date, user_profile, current_state, updates, state_schema, lang="en"
):
    """
    Elaborate on state updates. Semantic matching logic removed from validation.
    """
    states_not_updated = {k: v for k, v in current_state.items() if k not in updates["updated"]}

    state_changes = []
    for state_var, new_value in updates["updated"].items():
        old_value = updates["old"][state_var]
        state_changes.append({
            "variable": state_var,
            "from": old_value,
            "to": new_value,
            "possible_values": state_schema[state_var]
        })

    env_prompts = load_prompts("env", lang=lang, escape=False)
    prompt = env_prompts["elaborate_state_updates_prompt"].format(
        start_date=start_date,
        user_profile=user_profile,
        period_start=updates["period_start"],
        period_end=updates["period_end"],
        period_summary=updates["period_summary"],
        state_changes_json=json.dumps(state_changes, indent=2, ensure_ascii=False),
        states_not_updated_json=json.dumps(states_not_updated, indent=2, ensure_ascii=False),
    )

    messages = [{"role": "user", "content": prompt}]
    response = call_llm(messages, llm_config, json=True)

    try:
        result = json.loads(clean_json_string(response))
        events = result["events"]
        covered_states = set()

        for event_info in events:
            for state_var in event_info["states"]:
                if state_var not in updates["updated"]:
                    raise ValueError(f"Event mentions state variable '{state_var}' that wasn't updated")
                covered_states.add(state_var)

        if len(covered_states) != len(updates["updated"]):
            raise ValueError("Not all state changes are covered in the events.")

        return events

    except (json.JSONDecodeError, ValueError) as e:
        logger.error(f"Error parsing event elaboration: {e}\nRaw response: {response}")
        raise e