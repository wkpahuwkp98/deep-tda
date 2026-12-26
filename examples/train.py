"""Minimal full-batch Deep-TDA. The points are synthetic, not MD data."""
import torch
from torch import nn
torch.set_num_threads(1)
torch.manual_seed(42)

def points(n):
    centers = torch.tensor([[6.1,1.0],[5.1,2.0],[4.0,3.0]])
    labels = torch.arange(3).repeat_interleave(n)
    X = centers[labels] + torch.randn(3*n,2)*torch.tensor([.14,.12])
    return X, labels

class CV(nn.Module):
    def __init__(self,x):
        super().__init__()
        self.register_buffer("center",x.mean(0))
        self.register_buffer("scale",x.std(0,correction=0).clamp_min(1e-6))
        self.net=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self,x):
        return self.net((x-self.center)/self.scale)

def moments(z,y):
    groups=[z[y==k,0] for k in range(3)]
    if min(g.numel() for g in groups)<2:
        raise ValueError("each class needs at least two examples")
    mu=torch.stack([g.mean() for g in groups])
    sigma=torch.stack([(g.var(correction=0)+1.e-8).sqrt() for g in groups])
    return mu,sigma

def loss(z,y):
    mu,sigma=moments(z,y)
    target=z.new_tensor([-2.,0.,2.])
    return (mu-target).square().sum()+4*(sigma-.18).square().sum()

if __name__=="__main__":
    x,y=points(256)
    test,labels=points(128)
    model=CV(x)
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    for step in range(801):
        opt.zero_grad()
        err=loss(model(x),y)
        err.backward()
        opt.step()
        if step%200==0:
            print(step,"loss before update",round(err.item(),6))
    model.eval()
    for name,a,b in [("train",x,y),("test",test,labels)]:
        m,s=moments(model(a),b)
        print(name,"mean",m.detach().tolist(),"std",s.detach().tolist())
    assert torch.all((m-torch.tensor([-2.,0.,2.])).abs()<.1)
    traced=torch.jit.trace(model, x[:1])
    traced.save("cv.ptc")
    clone=torch.jit.load("cv.ptc").eval()
    pts=torch.tensor([[6.1,1.],[5.6,1.5],[5.1,2.],[4.6,2.5],[4.,3.],[5.7,2.8],[0.,0.]],requires_grad=True)
    a,b=model(pts),clone(pts)
    assert a.shape==(len(pts),1) and b.shape==a.shape
    ga=torch.autograd.grad(a.sum(),pts)[0]
    gb=torch.autograd.grad(b.sum(),pts)[0]
    assert torch.isfinite(gb).all()
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(ga,gb)
    for h in [.01,.001,.0001]:
        eye=h*torch.eye(2)
        fd=torch.cat([(clone(pts+e)-clone(pts-e))/(2*h) for e in eye],dim=1)
        print(h,"max |autograd - FD|",(fd-gb).abs().max().item())
        if h==.001:
            torch.testing.assert_close(fd,gb,atol=.002,rtol=.003)
    print("D, N, s, ds/dD, ds/dN")
    print(torch.cat([pts,b,gb],dim=1).detach())
    print("PLUMED two-distance check at D=5.1, N=2:",clone(pts[2:3]).item())
