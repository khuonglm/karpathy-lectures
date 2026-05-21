import random
from micrograd.engine import Value


class Module:
    def __init__(self):
        pass

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()
    
    def parameters(self):
        raise NotImplemented


class Neuron(Module):
    def __init__(self, nin, act):
        super().__init__()
        self.w = [Value(random.uniform(1, -1)) for _ in range(nin)]
        self.b = Value(0)
        self.act = act
    
    def __call__(self, x):
        val = sum(((xi * wi) for xi, wi in zip(x, self.w)), self.b)
        if self.act == 'relu':
            val = val.relu()
        elif self.act == 'tanh':
            val = val.tanh()
        return val

    def parameters(self):
        return self.w + [self.b]
    
    def __repr__(self):
        return f"{self.act} Neuron({len(self.w)})"


class Layer(Module):
    def __init__(self, nin, nout, act = 'relu'):
        super().__init__()
        self.neurons = [Neuron(nin, act) for _ in range(nout)]
        self.act = act
    
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
    
    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    def __init__(self, nin, nouts, act = 'relu', lact = ''):
        super().__init__()
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1], act if i != len(sz) - 2 else lact) for i in range(len(sz) - 1)]
    
    def __call__(self, x):
       for l in self.layers:
           x = l(x)
       return x
    
    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]
    
    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
