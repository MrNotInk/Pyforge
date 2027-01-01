"""Static analysis + optimization for PyForge.

Two jobs, inspired by Nuitka's pipeline and Cython's type system:

1. **Optimizer** (Nuitka-style): constant folding and dead-branch removal on
   the AST, so `LIMIT = 2 + 3 * 4` and `if False:` collapse before codegen.
2. **Type inference** (Cython-style): infer C types (`int`, `long`, `double`,
   `bint`) for parameters, locals and return values from annotations,
   literals, `range()` usage and simple arithmetic.  Anything uncertain is
   left as a Python object — this tool never guesses on strings/dicts/etc.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field

C_TYPES = {"int", "long", "double", "bint"}
_OBJECT = "object"

_ANNOTATION_MAP = {
    "int": "int",
    "float": "double",
    "double": "double",
    "bool": "bint",
    "bint": "bint",
    "long": "long",
}

_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift,
    ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.BitXor: operator.xor,
}


def annotation_name(node: ast.AST | None) -> str | None:
    """`int` / `typing.int` / `"float"` -> 'int' / 'float' / None."""
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Subscript):  # e.g. list[int] -> object side
        return annotation_name(node.value)
    return None


def annotation_to_c_type(node: ast.AST | None) -> str | None:
    return _ANNOTATION_MAP.get(annotation_name(node) or "")


def _literal_type(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool):
            return "bint"
        if isinstance(val, int):
            return "int"
        if isinstance(val, float):
            return "double"
        return _OBJECT
    return None


def _unify(a: str | None, b: str | None) -> str | None:
    # Strict: an unknown operand poisons the result to object.  A variable
    # is only declared with a C type when *every* assignment is known to
    # produce that type — guessing from one side of `obj + 1` is how you
    # get `cdef int sieve = bytearray(...)` nonsense.
    if a is None or b is None:
        return _OBJECT
    if a == _OBJECT or b == _OBJECT:
        return _OBJECT
    if a == b:
        return a
    # numeric promotion: double > long > int > bint
    if "double" in (a, b):
        return "double"
    if "long" in (a, b):
        return "long"
    if "int" in (a, b):
        return "int"
    return _OBJECT


def _merge(env: dict[str, str], name: str, t: str | None) -> None:
    """Record an assignment of type `t` to `name` in the environment."""
    if name not in env:
        env[name] = t if t is not None else _OBJECT
    else:
        env[name] = _unify(env[name], t)


def expr_type(node: ast.AST | None, env: dict[str, str]) -> str | None:
    """Best-effort C type of an expression; None = unknown."""
    if node is None:
        return None
    lit = _literal_type(node)
    if lit is not None:
        return lit
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp):
        lt, rt = expr_type(node.left, env), expr_type(node.right, env)
        if isinstance(node.op, ast.Div):
            # Python 3 `/` is true division: int / int -> float
            if lt in C_TYPES and rt in C_TYPES:
                return "double"
            return _unify(lt, rt)
        return _unify(lt, rt)
    if isinstance(node, ast.UnaryOp):
        return expr_type(node.operand, env)
    if isinstance(node, ast.IfExp):
        return _unify(expr_type(node.body, env), expr_type(node.orelse, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        # Return types of annotated module-level functions (interprocedural).
        # Stored under "()name" so they never collide with variable names.
        if ("()" + fname) in env:
            return env["()" + fname]
        return {"int": "int", "float": "double", "len": "long", "range": "long"}.get(fname)
    return None


@dataclass
class FuncAnalysis:
    name: str
    lineno: int
    end_lineno: int
    params: list[str] = field(default_factory=list)
    has_vararg: bool = False
    has_kwonly: bool = False
    is_method: bool = False
    has_decorators: bool = False
    is_async: bool = False
    is_nested: bool = False     # defined inside another function (no cpdef)
    has_closure: bool = False   # contains lambda/genexp (no cpdef: Cython forbids closures there)
    arg_types: dict[str, str] = field(default_factory=dict)             # aggressive inference
    arg_types_annotated: dict[str, str] = field(default_factory=dict)   # annotations only
    local_types: dict[str, str] = field(default_factory=dict)
    local_types_annotated: dict[str, str] = field(default_factory=dict)
    return_type: str | None = None
    return_type_annotated: str | None = None


@dataclass
class Analysis:
    functions: list[FuncAnalysis] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)


def _collect(node_list, env, assigned, annotated_locals, returns):
    """Walk statements in source order, harvesting assignments/returns.

    Nested functions, classes, lambdas and comprehensions are *not* descended
    into: their variables live in a different scope.
    """
    skip = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
            ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def visit(node):
        if isinstance(node, skip):
            return
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            ctype = annotation_to_c_type(node.annotation)
            if ctype:
                annotated_locals[node.target.id] = ctype
            if node.value is not None:
                t = expr_type(node.value, env)
                name = node.target.id
                assigned.add(name)
                _merge(env, name, t)
            return
        if isinstance(node, ast.Assign):
            t = expr_type(node.value, env)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
                    _merge(env, target.id, t)
                elif isinstance(target, ast.Tuple) and isinstance(node.value, (ast.Tuple, ast.List)) \
                        and len(target.elts) == len(node.value.elts):
                    # tuple unpacking: a, b = 0, 1  /  a, b = b, a + b
                    for elt_target, elt_value in zip(target.elts, node.value.elts):
                        if isinstance(elt_target, ast.Name):
                            elt_type = expr_type(elt_value, env)
                            assigned.add(elt_target.id)
                            _merge(env, elt_target.id, elt_type)
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            t = expr_type(node.value, env)
            assigned.add(node.target.id)
            _merge(env, node.target.id, t)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            t = None
            it = node.iter
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
                if it.func.id == "range":
                    t = "long"
                elif it.func.id == "enumerate":
                    t = "int"  # applies to first target only (handled below)
            targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
            for idx, target in enumerate(targets):
                if isinstance(target, ast.Name):
                    assigned.add(target.id)
                    # enumerate: only the index var gets the int treatment
                    env[target.id] = t if not (isinstance(it, ast.Call)
                                               and getattr(it.func, "id", None) == "enumerate"
                                               and idx > 0) else _OBJECT
                    if isinstance(it, ast.Call) and getattr(it.func, "id", None) == "enumerate" and idx > 0:
                        env[target.id] = _OBJECT
            for child in list(node.body) + list(node.orelse):
                visit(child)
            return
        if isinstance(node, ast.Return):
            if node.value is not None:
                returns.append(expr_type(node.value, env))
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in node_list:
        visit(stmt)


def analyze(source: str) -> Analysis:
    tree = ast.parse(source)
    analysis = Analysis()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            analysis.imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            analysis.imports.append(node.module)

    func_nodes = [n for n in ast.walk(tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    # Functions defined inside another function (any depth, through classes)
    # cannot be converted to cpdef — Cython only allows C function
    # definitions at module level or in cdef class bodies.
    nested_ids: set[int] = set()
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, inside_func = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if inside_func:
                    nested_ids.add(id(child))
                stack.append((child, True))
            else:
                stack.append((child, inside_func))

    # Interprocedural typing: a call to a module-level function whose return
    # annotation is a C-convertible type yields that type in the caller.
    # Only explicit annotations are used (no cross-function fixpoint), and a
    # name rebound inside the caller is not treated as the function.
    annotated_returns: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            ret = annotation_to_c_type(node.returns)
            if ret in C_TYPES:
                annotated_returns[node.name] = ret

    for fn in sorted(func_nodes, key=lambda n: n.lineno):
        pos_args = list(getattr(fn.args, "posonlyargs", [])) + list(fn.args.args)
        params = [a.arg for a in pos_args]
        kwonly = [a.arg for a in fn.args.kwonlyargs]

        arg_types: dict[str, str] = {}
        arg_types_annotated: dict[str, str] = {}
        defaults = [None] * (len(pos_args) - len(fn.args.defaults)) + list(fn.args.defaults)
        for arg, default in zip(pos_args, defaults):
            ann = annotation_to_c_type(arg.annotation)
            if ann:
                arg_types[arg.arg] = ann
                arg_types_annotated[arg.arg] = ann
                continue
            if default is not None:
                lit = _literal_type(default)
                if lit in C_TYPES:
                    arg_types[arg.arg] = lit
        # `for i in range(n)` / `range(n)` usage implies an integer-ish param
        for sub in ast.walk(fn):
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                    and sub.func.id == "range"):
                for arg in sub.args:
                    if isinstance(arg, ast.Name) and arg.id in params and arg.id not in arg_types:
                        arg_types[arg.id] = "long"
            if isinstance(sub, ast.Compare):
                sides = [sub.left] + list(sub.comparators)
                for side, other in zip(sides, sides[1:] + sides[:1]):
                    if isinstance(side, ast.Name) and side.id in params \
                            and side.id not in arg_types \
                            and isinstance(other, ast.Constant) \
                            and isinstance(other.value, int) and not isinstance(other.value, bool):
                        arg_types[side.id] = "int"
            if isinstance(sub, ast.BinOp) and isinstance(sub.right, ast.Name) \
                    and sub.right.id in params and sub.right.id not in arg_types_annotated \
                    and isinstance(sub.left, ast.Constant) and isinstance(sub.left.value, int):
                arg_types.setdefault(sub.right.id, "int")

        env = dict(arg_types)
        rebound = {a.arg for a in fn.args.args + fn.args.posonlyargs + fn.args.kwonlyargs}
        rebound |= {n.id for n in ast.walk(fn)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for callee, ret in annotated_returns.items():
            if callee not in rebound and callee != fn.name:
                env["()" + callee] = ret
        assigned: set[str] = set()
        annotated_locals: dict[str, str] = {}
        returns: list[str | None] = []
        _collect(fn.body, env, assigned, annotated_locals, returns)

        # params compared/operated with typed locals: `while it < max_iter`
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Compare):
                sides = [sub.left] + list(sub.comparators)
                for side, other in zip(sides, sides[1:] + sides[:1]):
                    if isinstance(side, ast.Name) and side.id in params \
                            and side.id not in arg_types_annotated \
                            and side.id not in arg_types:
                        other_type = expr_type(other, env)
                        if other_type in C_TYPES:
                            arg_types[side.id] = other_type
            elif isinstance(sub, ast.BinOp):
                for side, other in ((sub.left, sub.right), (sub.right, sub.left)):
                    if isinstance(side, ast.Name) and side.id in params \
                            and side.id not in arg_types_annotated \
                            and side.id not in arg_types:
                        other_type = expr_type(other, env)
                        if other_type in C_TYPES:
                            arg_types[side.id] = other_type

        # params reassigned with literal types get upgraded (aggressive mode)
        for name in params:
            if name in assigned and env.get(name) in C_TYPES and name not in arg_types_annotated:
                arg_types[name] = env[name]  # may be 'object' -> filtered later

        globals_declared = set()
        for sub in ast.walk(fn):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                # names from an enclosing scope must not be re-declared as locals
                globals_declared.update(sub.names)

        local_types = {k: v for k, v in env.items()
                       if k in assigned and k not in params and k not in globals_declared
                       and v in C_TYPES}
        local_types_annotated = {k: v for k, v in annotated_locals.items()
                                 if k not in params and k not in globals_declared}

        ret_ann = annotation_to_c_type(fn.returns)
        ret_type = ret_ann
        if ret_type is None and returns:
            merged: str | None = None
            for r in returns:
                merged = (r if r is not None else _OBJECT) if merged is None else _unify(merged, r)
            if merged in C_TYPES:
                ret_type = merged

        analysis.functions.append(FuncAnalysis(
            name=fn.name,
            lineno=fn.lineno,
            end_lineno=fn.end_lineno or fn.lineno,
            params=params,
            has_vararg=fn.args.vararg is not None or fn.args.kwarg is not None,
            has_kwonly=bool(kwonly),
            is_method=bool(params) and params[0] in ("self", "cls"),
            has_decorators=bool(fn.decorator_list),
            is_async=isinstance(fn, ast.AsyncFunctionDef),
            is_nested=id(fn) in nested_ids,
            has_closure=any(isinstance(sub, (ast.Lambda, ast.GeneratorExp,
                                             ast.FunctionDef, ast.AsyncFunctionDef))
                            for sub in ast.walk(fn) if sub is not fn),
            arg_types={k: v for k, v in arg_types.items() if v in C_TYPES},
            arg_types_annotated=arg_types_annotated,
            local_types=local_types,
            local_types_annotated=local_types_annotated,
            return_type=ret_type,
            return_type_annotated=ret_ann,
        ))
    return analysis


# --------------------------------------------------------------------------
# Optimizer: constant folding + dead-branch removal (Nuitka-style passes)
# --------------------------------------------------------------------------
class _Folder(ast.NodeTransformer):
    def __init__(self):
        self.folded = 0

    @staticmethod
    def _const(node):
        return node.value if isinstance(node, ast.Constant) else None

    def visit_BinOp(self, node):
        self.generic_visit(node)
        left, right = self._const(node.left), self._const(node.right)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)) \
                and not isinstance(left, bool) and not isinstance(right, bool):
            op = _BINOPS.get(type(node.op))
            if op is None:
                return node
            if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 10_000):
                return node
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                return node
            try:
                result = op(left, right)
            except Exception:
                return node
            self.folded += 1
            return ast.copy_location(ast.Constant(value=result), node)
        if isinstance(left, str) and isinstance(right, str) and isinstance(node.op, ast.Add):
            self.folded += 1
            return ast.copy_location(ast.Constant(value=left + right), node)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        val = self._const(node.operand)
        if isinstance(val, (int, float)) and isinstance(node.op, (ast.USub, ast.UAdd)):
            self.folded += 1
            new_val = -val if isinstance(node.op, ast.USub) else +val
            return ast.copy_location(ast.Constant(value=new_val), node)
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        test = self._const(node.test)
        if isinstance(test, (bool, int, float, str)) or test is None:
            if isinstance(node.test, ast.Constant):
                self.folded += 1
                return node.body if node.test.value else node.orelse
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant):
            self.folded += 1
            return node.body if node.test.value else node.orelse
        return node


def optimize_source(source: str) -> tuple[str, int]:
    """Constant-fold `source`; returns (new_source, transformations)."""
    tree = ast.parse(source)
    folder = _Folder()
    tree = folder.visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n", folder.folded
