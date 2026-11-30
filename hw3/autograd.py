"""
Homework 3, Part A — a micrograd-style scalar autodiff engine.

CS 4771/5771, Python for Machine Learning, Fall 2026.

Chris Wilhelm - wilh4372@vandals.udidaho.edu

Implement every method that raises ``NotImplementedError``. Pure Python only —
no numpy, no torch. Do not change names or signatures, and do not modify the
provided methods.

How the engine works
--------------------
Every arithmetic operation returns a new ``Value`` that remembers:

- ``data``      : the forward-pass float result,
- ``_prev``     : the set of parent ``Value`` nodes it was computed from,
- ``_backward`` : a closure that, given ``self.grad``, adds the correct
  local-gradient contributions to each parent's ``.grad`` (chain rule).

``backward()`` on the final output topologically sorts the graph, seeds
``self.grad = 1.0``, and calls every node's ``_backward`` in reverse
topological order.

``__add__`` and ``__mul__`` are provided: they are the Session 19 versions
(slide 23 and the reading's "Building autograd from scratch"), and every
operation you write follows the same pattern. The ``backward()`` printed in
that reading is recursive; Task 3 asks for one that is not.

IMPORTANT: gradients must be **accumulated** (``parent.grad += ...``), never
assigned, because a node can be used more than once in an expression.
"""

from __future__ import annotations

import math  # noqa: F401  (you will need it for exp and log)


class Value:
    """A scalar value with reverse-mode automatic differentiation."""

    # ------------------------------------------------------------------
    # Provided — do not modify.
    # ------------------------------------------------------------------

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op  # for debugging / graph drawing

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    # __add__ and __mul__ as built in Session 19 (slide 23; reading, "Building
    # autograd from scratch: a micro Value class"), with the _op label added.
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(a+b)/da = 1, d(a+b)/db = 1: pass out.grad through unchanged
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(a*b)/da = b, d(a*b)/db = a: scale out.grad by the other factor
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    # Reflected/derived operators that delegate to the ones above and below.
    def __radd__(self, other):          # other + self
        return self + other

    def __rmul__(self, other):          # other * self
        return self * other

    def __rsub__(self, other):          # other - self
        return (-self) + other

    def __rtruediv__(self, other):      # other / self
        return self ** -1 * other

    # ------------------------------------------------------------------
    # Task 1 — power and the derived operators (10 points)
    # ------------------------------------------------------------------

    def __pow__(self, other):
        """Return a new Value for ``self ** other``.

        ``other`` must be an int or float (NOT a Value) — raise an
        ``AssertionError`` or ``TypeError`` otherwise. The result's only
        parent is ``self`` (the exponent is a constant, not a node). Local
        gradient: d(a**n)/da = n * a**(n-1).
        """
        if isinstance(other, Value):
            raise TypeError("The exponent \"other\" must be a constant (int or float), not a value.")
        elif not isinstance(other, (int, float)):
            raise AssertionError("The exponent \"other\" must be an int or float.")
        n_other = float(other)
        out_data = self.data ** n_other  #  calculate "power"
        out = Value(out_data, (self,), "**")

        def _backward():
            grad_self = n_other * (self.data ** (n_other - 1))  # per the stub, = N * a**(n-1)
            self.grad += grad_self * out.grad
            
        out._backward = _backward
        return out

    def __neg__(self):
        """Return ``-self`` (hint: one-liner using ``__mul__``)."""
        #  negation: -A = A * -1
        return self.__mul__(Value(-1.0))
        
    def __sub__(self, other):
        """Return ``self - other`` (hint: one-liner using add and neg)."""
        #  subtraction: A - B = A + (-B)
        return self.__add__(other.__neg__())
        
    def __truediv__(self, other):
        """Return ``self / other`` (hint: one-liner using mul and pow)."""
        # division: A / B = A * B^(-1)
        other = other if isinstance(other, Value) else Value(other)
        return self.__mul__(other.__pow__(float(-1.0)))

    # ------------------------------------------------------------------
    # Task 2 — relu, exp and log (15 points)
    # ------------------------------------------------------------------

    def relu(self):
        """Return a new Value for ``max(0, self.data)``.

        The result's only parent is ``self``. Local gradient: 1 where the
        input is > 0, else 0 (use 0 at exactly 0).
        """
        # relu: max(0, z)
        
        out_data = max(0.0, self.data)         #  calculate max(0, z)
        out = Value(out_data, (self,), "relu")

        def _backward(): 
            if self.data > 0:
                local_gradient = 1.0
            else:
                local_gradient = 0.0

            self.grad += local_gradient * out.grad   # gradient tracking

        out._backward = _backward
        return out
        
    def exp(self):
        """Return a new Value for ``e ** self.data`` (use ``math.exp``).

        The result's only parent is ``self``. Local gradient:
        d(e**a)/da = e**a.
        """
        #  exp: e^z
        out_data = math.exp(self.data)
        out = Value(out_data, (self,), "exp")

        def _backward():
            local_gradient = out_data  #  we already calculated the local gradient, it's e^a saved in out_data.
            self.grad += local_gradient * out.grad

        out._backward = _backward
        return out
        
    def log(self):
        """Return a new Value for the natural logarithm of ``self.data``.

        Use ``math.log``. If ``self.data <= 0`` the logarithm is undefined:
        raise a ``ValueError`` instead of returning a node. The result's only
        parent is ``self``. Local gradient: d(ln a)/da = 1 / a.
        """
        #  log: ln(z)
        if self.data <= 0:
            raise ValueError("Logarithm is only defined for positive numbers.")
        else:
            out_data = math.log(self.data)    # logarithm
            
        out = Value(out_data, (self,), "log")

        def _backward(): 
            local_gradient = 1.0 / self.data      #   per the stub, = 1 / a
            self.grad += local_gradient * out.grad
        
        out._backward = _backward
        return out
            
    # ------------------------------------------------------------------
    # Task 3 — backward, without recursion (20 points)
    # ------------------------------------------------------------------

    def backward(self):
        """Run reverse-mode autodiff from this node, WITHOUT recursion.

        The Session 19 version finds the topological order with a helper,
        ``build(v)``, that calls itself once per level of the graph. Python
        stops a recursion at about 1,000 nested calls (``RecursionError``),
        and summing a loss over a thousand examples with
        ``loss = loss + term`` already builds a graph that deep. Do the same
        walk with an explicit stack (a Python list) instead of the call
        stack. Calling ``sys.setrecursionlimit`` is not a solution: the tests
        run under the default limit and fail if it changes.

        Steps:
        1. Build a topological ordering of every node reachable through
           ``_prev``, in which each node comes after all of its parents.
           Keep a visited set, so a node used in several places is listed
           once.
        2. Set ``self.grad = 1.0`` (d out / d out).
        3. Call ``node._backward()`` for every node in reverse topological
           order.
        """
        torder = []      #  topological order
        visited = set()  #  visited nodes

        stack = [(self, False)]  # the stack and a boolean to track if we add to the topological order
    
        while stack:
            vis, parental = stack.pop()

            if parental:
                torder.append(vis)  #  if parents have been processed, add the node to the t order.
                continue
                
            if vis in visited:  # skip nodes we have already visited.
                continue
        
            visited.add(vis)  # it's visited

            stack.append((vis, True))  # put the current node back on the stack so it is processed after its parents
            for parent in vis._prev:
                if parent not in visited:
                    stack.append((parent, False))

        self.grad = 1.0

        for vis in reversed(torder):
            vis._backward()