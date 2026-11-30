"""Autograder tests for Homework 3 Part A (autograd.py). Do not modify.

Pure Python — no numpy/torch required. Run from hw3/:  pytest tests/ -v

Each test class belongs to one task. Task 1 and Task 2 tests use only the
provided __add__/__mul__ plus the operations of that task; every gradient test
goes through backward(), so they need a working Task 3 (the recursive version
from the Session 19 reading is enough on these small graphs). Task 3's tests
use only the provided operations.
"""

import importlib.util
import math
import signal
import sys
import threading
from pathlib import Path

import pytest

# Load autograd.py under a unique module name so a repo-wide pytest run does
# not collide with other assignments' modules of the same file name.
_AUTOGRAD_PATH = Path(__file__).resolve().parents[1] / "autograd.py"
_spec = importlib.util.spec_from_file_location("hw3_autograd", _AUTOGRAD_PATH)
autograd = importlib.util.module_from_spec(_spec)
sys.modules["hw3_autograd"] = autograd
_spec.loader.exec_module(autograd)

Value = autograd.Value

DEFAULT_RECURSION_LIMIT = 1000  # CPython's default
TIME_LIMIT_S = 120  # per deep-graph test; a correct backward() needs well under 1 s
MAX_CALL_DEPTH = 50  # an iterative backward() nests 2 or 3 calls deep


def numeric_grad(f, args, i, h=1e-5):
    """Central finite difference of f with respect to its i-th float argument."""
    up = [Value(a + h if k == i else a) for k, a in enumerate(args)]
    down = [Value(a - h if k == i else a) for k, a in enumerate(args)]
    return (f(*up).data - f(*down).data) / (2 * h)


def check_against_finite_differences(f, args):
    values = [Value(a) for a in args]
    out = f(*values)
    out.backward()
    for i, v in enumerate(values):
        assert v.grad == pytest.approx(numeric_grad(f, args, i), rel=1e-4), (
            f"d f / d arg{i}: backward gave {v.grad}")


# ======================================================================
# Task 1 — __pow__, __neg__, __sub__, __truediv__
# ======================================================================

class TestArithmeticForward:
    def test_constants_are_wrapped(self):
        x, y = Value(2.0), Value(4.0)
        assert (x - 1).data == pytest.approx(1.0)
        assert (1 - x).data == pytest.approx(-1.0)
        assert (x / 2).data == pytest.approx(1.0)
        assert (8 / x).data == pytest.approx(4.0)
        assert (x - y).data == pytest.approx(-2.0)
        assert (y / x).data == pytest.approx(2.0)

    def test_pow_and_neg(self):
        x = Value(3.0)
        assert (x ** 2).data == pytest.approx(9.0)
        assert (x ** -1).data == pytest.approx(1.0 / 3.0)
        assert (Value(4.0) ** 0.5).data == pytest.approx(2.0)
        assert (-x).data == pytest.approx(-3.0)

    def test_pow_rejects_value_exponent(self):
        with pytest.raises((AssertionError, TypeError)):
            Value(2.0) ** Value(3.0)

    def test_graph_bookkeeping(self):
        x = Value(2.0)
        z = x ** 3
        assert z._prev == {x}  # the exponent is a constant, not a node


class TestArithmeticGradients:
    def test_pow_grad(self):
        # f = x**3 ; df/dx = 3x^2 = 12 at x=2
        x = Value(2.0)
        f = x ** 3
        f.backward()
        assert x.grad == pytest.approx(12.0)

    def test_negative_and_fractional_exponents(self):
        # d(x**-2)/dx = -2/x^3 = -0.25 at x=2 ; d(x**0.5)/dx = 0.5/sqrt(x) = 0.25 at x=4
        x = Value(2.0)
        (x ** -2).backward()
        assert x.grad == pytest.approx(-0.25)
        y = Value(4.0)
        (y ** 0.5).backward()
        assert y.grad == pytest.approx(0.25)

    def test_neg_grad(self):
        x = Value(3.0)
        (-x).backward()
        assert x.grad == pytest.approx(-1.0)

    def test_sub_div_grads(self):
        # f = (a - b) / c at a=5, b=1, c=2 -> f = 2
        # df/da = 1/c = 0.5 ; df/db = -0.5 ; df/dc = -(a-b)/c^2 = -1
        a, b, c = Value(5.0), Value(1.0), Value(2.0)
        f = (a - b) / c
        f.backward()
        assert f.data == pytest.approx(2.0)
        assert a.grad == pytest.approx(0.5)
        assert b.grad == pytest.approx(-0.5)
        assert c.grad == pytest.approx(-1.0)

    def test_constant_over_value_grad(self):
        # f = 8 / x ; df/dx = -8/x^2 = -2 at x=2  (uses the provided __rtruediv__)
        x = Value(2.0)
        (8 / x).backward()
        assert x.grad == pytest.approx(-2.0)

    def test_pow_node_reused_accumulates(self):
        # f = x**2 + x**3 -> df/dx = 2x + 3x^2 = 16 at x=2
        x = Value(2.0)
        f = x ** 2 + x ** 3
        f.backward()
        assert x.grad == pytest.approx(16.0)

    def test_matches_numeric_gradient(self):
        def f(a, b):
            return (a * b - b ** 3) / (a + 1) + a ** 0.5 - 2 / b

        check_against_finite_differences(f, [2.0, 3.0])


# ======================================================================
# Task 2 — relu, exp, log
# ======================================================================

class TestUnaryForward:
    def test_relu_forward(self):
        assert Value(-4.0).relu().data == pytest.approx(0.0)
        assert Value(0.0).relu().data == pytest.approx(0.0)
        assert Value(2.5).relu().data == pytest.approx(2.5)
        x = Value(1.0)
        assert x.relu()._prev == {x}

    def test_exp_forward(self):
        assert Value(0.0).exp().data == pytest.approx(1.0)
        assert Value(1.0).exp().data == pytest.approx(math.e)
        assert Value(-2.0).exp().data == pytest.approx(math.exp(-2.0))
        x = Value(1.0)
        assert x.exp()._prev == {x}

    def test_log_forward(self):
        assert Value(1.0).log().data == pytest.approx(0.0)
        assert Value(math.e).log().data == pytest.approx(1.0)
        assert Value(0.5).log().data == pytest.approx(math.log(0.5))
        x = Value(2.0)
        assert x.log()._prev == {x}

    def test_log_rejects_non_positive(self):
        with pytest.raises(ValueError):
            Value(0.0).log()
        with pytest.raises(ValueError):
            Value(-3.0).log()


class TestReluChainRule:
    def test_active_neuron(self):
        # h = relu(x*w + b) with x=1, w=2, b=-1 -> pre-activation 1 > 0
        x, w, b = Value(1.0), Value(2.0), Value(-1.0)
        h = (x * w + b).relu()
        h.backward()
        assert h.data == pytest.approx(1.0)
        assert w.grad == pytest.approx(1.0)   # dh/dw = x
        assert x.grad == pytest.approx(2.0)   # dh/dx = w
        assert b.grad == pytest.approx(1.0)

    def test_dead_neuron_blocks_gradient(self):
        # pre-activation = 1*2 - 5 = -3 < 0 -> all grads 0
        x, w, b = Value(1.0), Value(2.0), Value(-5.0)
        h = (x * w + b).relu()
        h.backward()
        assert h.data == pytest.approx(0.0)
        assert x.grad == pytest.approx(0.0)
        assert w.grad == pytest.approx(0.0)
        assert b.grad == pytest.approx(0.0)

    def test_zero_input_passes_no_gradient(self):
        x = Value(0.0)
        x.relu().backward()
        assert x.grad == pytest.approx(0.0)

    def test_two_layer_chain(self):
        # y = relu(relu(x*2) * 3) at x=1 -> y = 6, dy/dx = 6
        x = Value(1.0)
        y = ((x * 2).relu() * 3).relu()
        y.backward()
        assert y.data == pytest.approx(6.0)
        assert x.grad == pytest.approx(6.0)

    def test_relu_node_reused_accumulates(self):
        # y = relu(x) + relu(x) -> dy/dx = 2 at x=3
        x = Value(3.0)
        y = x.relu() + x.relu()
        y.backward()
        assert x.grad == pytest.approx(2.0)


class TestExpLogGradients:
    def test_exp_grad(self):
        # d(e^x)/dx = e^x
        x = Value(1.5)
        x.exp().backward()
        assert x.grad == pytest.approx(math.exp(1.5))

    def test_log_grad(self):
        # d(ln x)/dx = 1/x = 0.25 at x=4
        x = Value(4.0)
        x.log().backward()
        assert x.grad == pytest.approx(0.25)

    def test_log_of_exp_is_identity(self):
        # ln(e^x) = x -> gradient 1, through both local rules
        x = Value(0.7)
        y = x.exp().log()
        y.backward()
        assert y.data == pytest.approx(0.7)
        assert x.grad == pytest.approx(1.0)

    def test_softplus_chain(self):
        # f = ln(1 + e^x) ; df/dx = e^x / (1 + e^x) = sigmoid(x)
        x = Value(-1.0)
        f = (x.exp() + 1).log()
        f.backward()
        assert f.data == pytest.approx(math.log1p(math.exp(-1.0)))
        assert x.grad == pytest.approx(1.0 / (1.0 + math.exp(1.0)))

    def test_exp_node_reused_accumulates(self):
        # f = e^x * x -> df/dx = e^x * x + e^x = 2e at x=1
        x = Value(1.0)
        f = x.exp() * x
        f.backward()
        assert x.grad == pytest.approx(2 * math.e)

    def test_log_node_reused_accumulates(self):
        # f = ln(x) + ln(x) -> df/dx = 2/x = 0.5 at x=4
        x = Value(4.0)
        f = x.log() + x.log()
        f.backward()
        assert x.grad == pytest.approx(0.5)

    def test_matches_numeric_gradient(self):
        # Smooth around the chosen point (relu input stays > 0, log input > 0).
        def f(a, b):
            return ((a * b + b * b * b).relu() + (a + b * -1.0).exp() * a
                    + (a * b + 1.0).log())

        check_against_finite_differences(f, [2.0, 3.0])


# ======================================================================
# Task 3 — backward()
# ======================================================================

class TestBackwardAccumulates:
    """Small graphs, provided operations only."""

    def test_add_grads(self):
        x, y = Value(2.0), Value(3.0)
        z = x + y
        z.backward()
        assert z.grad == pytest.approx(1.0)
        assert x.grad == pytest.approx(1.0)
        assert y.grad == pytest.approx(1.0)

    def test_mul_grads(self):
        x, y = Value(2.0), Value(3.0)
        z = x * y
        z.backward()
        assert x.grad == pytest.approx(3.0)  # dz/dx = y
        assert y.grad == pytest.approx(2.0)  # dz/dy = x

    def test_composite_expression(self):
        # z = x*y + x ; dz/dx = y + 1 = 4, dz/dy = x = 2
        x, y = Value(2.0), Value(3.0)
        z = x * y + x
        z.backward()
        assert z.data == pytest.approx(8.0)
        assert x.grad == pytest.approx(4.0)
        assert y.grad == pytest.approx(2.0)

    def test_node_reused_twice_accumulates(self):
        # y = x + x -> dy/dx = 2
        x = Value(3.0)
        y = x + x
        y.backward()
        assert x.grad == pytest.approx(2.0)

    def test_node_reused_in_two_paths(self):
        # z = x*x + x -> dz/dx = 2x + 1 = 7 at x=3
        x = Value(3.0)
        z = x * x + x
        z.backward()
        assert x.grad == pytest.approx(7.0)

    def test_inner_node_reused_along_paths_of_different_lengths(self):
        # a = 2x ; z = (a*a)*1 + a -> dz/da = 2a + 1, dz/dx = 2(2a + 1) = 26 at x=3.
        # a reaches z directly and through two multiplications: a must not
        # pass its gradient on to x until both paths have reported. Which path
        # a walk meets first follows set order, which varies from graph to
        # graph, so the check runs on twenty separate copies.
        graphs = []
        for _ in range(20):
            x = Value(3.0)
            a = x * 2
            z = (a * a) * 1.0 + a
            z.backward()
            graphs.append(z)  # keep each copy alive so no two share memory
            assert z.data == pytest.approx(42.0)
            assert a.grad == pytest.approx(13.0)
            assert x.grad == pytest.approx(26.0)


@pytest.fixture
def default_recursion_limit():
    """Run under CPython's default recursion limit, and refuse any change to it."""
    real_setrecursionlimit = sys.setrecursionlimit
    original = sys.getrecursionlimit()
    real_setrecursionlimit(DEFAULT_RECURSION_LIMIT)

    def refuse(limit):
        raise AssertionError(
            "backward() must not change the recursion limit: build the "
            "topological order with an explicit stack instead")

    sys.setrecursionlimit = refuse
    try:
        yield
    finally:
        sys.setrecursionlimit = real_setrecursionlimit
        real_setrecursionlimit(original)


@pytest.fixture
def time_limit():
    """Stop a runaway backward() instead of hanging the whole test run.

    A correct backward() takes well under a second on these graphs. The limit
    only catches work that explodes, such as a walk with no visited set on a
    graph full of shared nodes. It needs SIGALRM, so on Windows it does nothing.
    """
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum, frame):
        raise TimeoutError(f"backward() was still running after {TIME_LIMIT_S} s")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(TIME_LIMIT_S)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def peak_call_depth(fn):
    """How deeply Python calls nest while fn() runs (fn itself counts as 1)."""
    depth = peak = 0

    def profiler(frame, event, arg):
        nonlocal depth, peak
        if event == "call":
            depth += 1
            peak = max(peak, depth)
        elif event == "return":
            depth -= 1

    sys.setprofile(profiler)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return peak


def backward_without_recursion(out):
    """Run out.backward() and fail if Python calls nested more than a few deep."""
    depth = peak_call_depth(out.backward)
    assert depth <= MAX_CALL_DEPTH, (
        f"backward() nested {depth} Python calls deep: it is still recursive")


def chain_of_diamonds(x, rounds):
    """Send y to the next node along a short path (one multiplication) and a
    long one (three): 5 operations per round, and d(next)/dy = 0.5 + 0.5 = 1."""
    y = x
    for _ in range(rounds):
        y = ((y * 0.5) * 1.0) * 1.0 + y * 0.5
    return y


@pytest.mark.usefixtures("default_recursion_limit", "time_limit")
class TestIterativeBackward:
    """Graphs far deeper than the recursion limit, provided operations only."""

    def test_chain_of_20000_operations(self):
        # 10,000 rounds of (* 1.0, + 1.0): each node feeds the next one.
        x = Value(1.0)
        y = x
        for _ in range(10_000):
            y = y * 1.0 + 1.0
        backward_without_recursion(y)
        assert y.data == pytest.approx(10_001.0)
        assert x.grad == pytest.approx(1.0)
        assert sys.getrecursionlimit() == DEFAULT_RECURSION_LIMIT, (
            "backward() changed the recursion limit")

    def test_loss_summed_over_20000_terms(self):
        # loss = loss + w*2 twenty thousand times: a chain 20,000 additions
        # deep, with w reused in every term.
        w = Value(0.5)
        loss = Value(0.0)
        for _ in range(20_000):
            loss = loss + w * 2.0
        backward_without_recursion(loss)
        assert loss.data == pytest.approx(20_000.0)
        assert w.grad == pytest.approx(40_000.0)
        assert sys.getrecursionlimit() == DEFAULT_RECURSION_LIMIT, (
            "backward() changed the recursion limit")

    def test_chain_of_4000_diamonds(self):
        # x.grad is exactly 1 only if every node waits for both of its paths
        # before passing gradient on, and runs its _backward exactly once.
        x = Value(1.0)
        chain_of_diamonds(x, 10).backward()  # 50 operations: fails fast
        assert x.grad == pytest.approx(1.0), "wrong on a chain of 10 diamonds"

        x = Value(1.0)
        y = chain_of_diamonds(x, 4_000)      # 20,000 operations
        backward_without_recursion(y)
        assert y.data == pytest.approx(1.0)
        assert x.grad == pytest.approx(1.0)
        assert sys.getrecursionlimit() == DEFAULT_RECURSION_LIMIT, (
            "backward() changed the recursion limit")

    def test_call_depth_does_not_grow_with_the_graph(self):
        # A recursive walk nests one call per level of the graph, so it goes
        # deeper on a longer chain even when the chain fits under the limit.
        def chain(rounds):
            y = Value(1.0)
            for _ in range(rounds):
                y = y * 1.0 + 1.0
            return y

        small, big = chain(5), chain(300)
        shallow = peak_call_depth(small.backward)
        deep = peak_call_depth(big.backward)
        assert deep - shallow < 20, (
            f"call depth grew from {shallow} to {deep} frames when the graph "
            "went from 10 to 600 operations deep: backward() is still recursive")
