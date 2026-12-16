"""BFCL multi-turn execution (rewritten from bfcl_eval/eval_checker/multi_turn_eval/multi_turn_utils.py, see
NOTICE): the same signature and semantics, but calls are parsed with ``ast`` (plain calls with literal arguments)
and invoked by method name -- no ``eval()`` of model output -- and instances live in a module registry."""

import ast
import copy
import importlib
import inspect
import json
import re
import threading

CLASS_FILE_PATH_MAPPING = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
}
STATELESS_CLASSES = ["MathAPI"]
FORBIDDEN = ["kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"]

_REGISTRY: dict = {}
_LOCK = threading.Lock()


def new_instance(class_name: str, initial_config: dict, long_context: bool = False):
    module = importlib.import_module(f"{__package__}.func_source_code.{CLASS_FILE_PATH_MAPPING[class_name]}")
    inst = getattr(module, class_name)()
    if class_name not in STATELESS_CLASSES:
        inst._load_scenario(copy.deepcopy(initial_config.get(class_name, {})), long_context=long_context)
    return inst


def reset(prefix: str) -> None:
    """Drop the instances of one grading / episode namespace."""
    with _LOCK:
        for k in [k for k in _REGISTRY if k.startswith(prefix)]:
            del _REGISTRY[k]


def parse_call(func_call: str) -> tuple[str, list, dict]:
    """'name(arg, k=v)' -> (name, args, kwargs); literal arguments only."""
    node = ast.parse(func_call.strip(), mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError(f"not a function call: {func_call[:80]}")
    f = node.func
    name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
    if name is None:
        raise ValueError(f"unsupported callee in {func_call[:80]}")
    args = [ast.literal_eval(a) for a in node.args]
    kwargs = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg is not None}
    return name, args, kwargs


def invoke(instances: dict, name: str, args: list, kwargs: dict) -> str:
    """Call one method on the instance that has it; the result stringified as upstream."""
    if name in FORBIDDEN:
        raise Exception(f"Function call {name} is not allowed.")
    for inst in reversed(list(instances.values())):  # upstream: the last class with the name wins
        if name.startswith("_"):
            break
        m = getattr(inst, name, None)
        if m is not None and inspect.ismethod(m):
            res = m(*args, **kwargs)
            if type(res) == str:  # noqa: E721 (upstream semantics)
                return res
            if type(res) == dict:  # noqa: E721
                try:
                    return json.dumps(res)
                except Exception:  # noqa: BLE001
                    return str(res)
            return str(res)
    raise NameError(f"name '{name}' is not defined")


def execute_multi_turn_func_call(func_call_list, initial_config, involved_classes, model_name, test_entry_id,
                                 long_context=False, is_evaL_run=False):
    if is_evaL_run:
        model_name += "_eval"
    involved_instances = {}
    for class_name in involved_classes:
        key = re.sub(r"[-./:]", "_", f"{model_name}_{test_entry_id}_{class_name}_instance")
        with _LOCK:
            inst = _REGISTRY.get(key)
            if inst is None:
                inst = _REGISTRY[key] = new_instance(class_name, initial_config, long_context)
        involved_instances[class_name] = inst
    results = []
    for func_call in func_call_list:
        try:
            name, args, kwargs = parse_call(func_call)
            results.append(invoke(involved_instances, name, args, kwargs))
        except Exception as e:  # noqa: BLE001
            results.append(f"Error during execution: {str(e)}")
    return results, involved_instances


def is_empty_execute_response(input_list: list):
    if len(input_list) == 0:
        return True
    if len(input_list) == 1 and len(input_list[0]) == 0:
        return True
    return False
