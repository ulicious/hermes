"""Read legacy result literals and write version-independent numeric values."""

import ast
import math

import numpy as np
import pandas as pd


def normalize_numpy_values(value):
    """Convert nested NumPy scalars to native Python values, preserving tuples."""
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.complexfloating):
        return complex(value)
    if isinstance(value, np.generic):
        return normalize_numpy_values(value.item())
    if isinstance(value, np.ndarray):
        return normalize_numpy_values(value.tolist())
    if isinstance(value, list):
        return [normalize_numpy_values(item) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_numpy_values(item) for item in value)
    if isinstance(value, dict):
        return {normalize_numpy_values(key): normalize_numpy_values(item)
                for key, item in value.items()}
    if isinstance(value, set):
        return {normalize_numpy_values(item) for item in value}
    return value


def prepare_result_for_csv(result):
    """Normalize nested cells without modifying the input Series or DataFrame."""
    if isinstance(result, pd.Series):
        return result.map(normalize_numpy_values)
    result = result.copy()
    for column in result.select_dtypes(include=['object']).columns:
        result[column] = result[column].map(normalize_numpy_values)
    return result


_NUMPY_SCALARS = {
    name: getattr(np, name) for name in (
        'float16', 'float32', 'float64', 'longdouble',
        'int8', 'int16', 'int32', 'int64', 'int_', 'intp',
        'uint8', 'uint16', 'uint32', 'uint64', 'uint', 'uintp',
        'complex64', 'complex128', 'clongdouble', 'bool_', 'str_', 'bytes_',
    )
}
_SPECIAL_VALUES = {'nan': math.nan, 'inf': math.inf}


class _NormalizeResultLiteral(ast.NodeTransformer):
    def visit_Name(self, node):
        if node.id in _SPECIAL_VALUES:
            return ast.copy_location(ast.Constant(_SPECIAL_VALUES[node.id]), node)
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in ('np', 'numpy'):
            values = dict(_SPECIAL_VALUES, True_=True, False_=False)
            if node.attr in values:
                return ast.copy_location(ast.Constant(values[node.attr]), node)
        return node

    def visit_Call(self, node):
        # Only known NumPy scalar constructors with one literal argument are
        # accepted. Never evaluate arbitrary calls or attributes from CSV data.
        function = node.func
        if not (isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id in ('np', 'numpy')
                and function.attr in _NUMPY_SCALARS
                and len(node.args) == 1 and not node.keywords):
            raise ValueError('Unsupported call in result literal')
        argument = ast.literal_eval(self.visit(node.args[0]))
        if not isinstance(argument, (bool, int, float, complex, str, bytes)):
            raise ValueError('NumPy scalar requires a literal scalar argument')
        try:
            value = normalize_numpy_values(_NUMPY_SCALARS[function.attr](argument))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('Invalid NumPy scalar in result literal') from error
        return ast.copy_location(ast.Constant(value), node)


def parse_result_literal(value):
    """Read plain literals and NumPy 2 scalar reprs without executing CSV text."""
    if not isinstance(value, str):
        return normalize_numpy_values(value)
    tree = ast.parse(value.strip(), mode='eval')
    try:
        return ast.literal_eval(tree)
    except ValueError:
        tree = _NormalizeResultLiteral().visit(tree)
        return ast.literal_eval(tree)
