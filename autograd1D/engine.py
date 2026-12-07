class Value:
    """ stores a single scalar value and its gradient  """
    def __init__(self, data, _children=(),_op='', label=''):
        self.data=data
        self.grad=0.0
        self.label= label
        self._prev=set(_children)
        self._op=_op
        self._backward= lambda:None
    
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data+other.data, (self, other),'+') 
        ##python Closure
        ##注意+=，多线路是【和】
        def _backward():
            print('test')
            self.grad += out.grad
            other.grad += out.grad
        out._backward=_backward
        return out
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data*other.data, (self, other), '*')
        ##python Closure
        ##注意+=， 多线路是【和】
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only support int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')
        ##注意+=
        def _backward():
            self.grad += (other*self.data**(other-1))*out.grad
        out._backward=_backward
        return out

    def relu(self):
        out=Value(0 if self.data < 0 else self.data, (self,), 'ReLu')
        #注意+=
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out
    ## Eventually the top Value-node needs to call backward
    def backward(self):

        ##topological order all of the children in the DAG
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        
        # go one variable at a time and apply the chain rule to get its gradient
        self.grad=1.0
        ##Leaf nodes has _backward = lambda : None
        for v in reversed(topo):
            v._backward()
    def __neg__(self):
        return self * -1
    def __radd__(self, other): # other + self
        return self + other
    def __sub__(self, other):
        return self + (-other)
    def __rsub__(self, other): # other - self
        return other + (-self)
    def __rmul__(self, other): # other * self
        return self * other
    def __truediv__(self, other): # self / other
        return self * other**-1
    def __rtruediv__(self, other): #other / self
        return other * self**-1
    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
# ## small test       
# x = Value(-4.0)
# z = 2 * x + 2 + x
# q = z.relu() + z * x
# h = (z * z).relu()
# y = h + q + q * x
# y.backward()

a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')
e = a*b; e.label = 'e'
d = e + c; d.label = 'd'
f = Value(-2.0, label='f')
L = d * f; L.label = 'L'
from graphviz import Digraph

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
    dot.node(name = uid, label = "{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape='record')
    if n._op:
      # if this value is a result of some operation, create an op node for it
      dot.node(name = uid + n._op, label = n._op)
      # and connect this node to it
      dot.edge(uid + n._op, uid)

  for n1, n2 in edges:
    # connect n1 to the op node of n2
    dot.edge(str(id(n1)), str(id(n2)) + n2._op)

  return dot

draw_dot(L)
