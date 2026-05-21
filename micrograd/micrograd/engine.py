import math

class Value:
    def __init__(self, data, _children = (), _op = ''):
        self.data = data
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.grad = 0.0
    
    def __repr__(self):
        return f"Value(value={self.data}, grad={self.grad})"
    
    def zero_grad(self):
        self.grad = 0.0
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward

        return out
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = _backward
        return out
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only support power of int/float"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        
        out._backward = _backward
        return out
    
    def tanh(self):
        tanhx = (math.exp(2 * self.data) - 1) / (math.exp(2 * self.data) + 1)
        out = Value(tanhx, (self,), "tanh")

        def _backward():
            self.grad += (1 - tanhx ** 2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        relux = self.data if self.data >= 0 else 0
        out = Value(relux, (self,), "relu")

        def _backward():
            self.grad += out.grad if self.data >= 0 else 0

        out._backward = _backward
        return out
    
    def backward(self):
        # this is a DAG => build rpo
        topo = []
        visited = set()
        def dfs(node):
            for child in node._prev:
                if child not in visited:
                    visited.add(child)
                    dfs(child)
            
            topo.append(node)
        dfs(self)
        topo = topo[::-1]

        # apply chain rule to each node to calculate
        # derivative with respect to this node
        self.grad = 1.0
        for node in topo:
            node._backward()

    def __radd__(self, other): # other + self
        return self + other
    
    def __neg__(self): # -self
        return self * -1
    
    def __sub__(self, other): # self - other
        return self + (-other)
    
    def __rsub__(self, other): # other - self
        return other + (-self)
    
    def __rmul__(self, other): # other * self
        return self * other
    
    def __truediv__(self, other):
        # a/b = a * (1/b) = a * (b**-1)
        return self * (other ** (-1))
    
    def __rtruediv__(self, other):
        return other * (self ** (-1))

def trace(root):
    # builds a set of all nodes and edges in a graph
    nodes, edges = set(), set()
    def build(v):
        if v not in nodes:
            nodes.add(v)
        for child in v._prev:
            edges.add((child, v))
            build(child)

    build(root)
    return nodes, edges

def draw_dot(root):
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # LR = left to right
    
    nodes, edges = trace(root)
    for n in nodes:
        uid = str(id(n))
        # for any value in the graph, create a rectangular ('record') node for it
        dot.node(name = uid, label = "{ data %.4f | grad %.4f }" % (n.data, n.grad), shape='record')
        if n._op:
            # if this value is a result of some operation, create an op node for it
            dot.node(name = uid + n._op, label = n._op)
            # and connect this node to it
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot
