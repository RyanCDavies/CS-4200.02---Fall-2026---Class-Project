"""Python translation of A2 picker.js CART, bootstrapping and majority voting."""
import math
import numpy as np

def random(seed=42):
    def rng():
        nonlocal seed
        seed=(seed+0x6D2B79F5)&0xffffffff
        t=((seed^(seed>>15))*(1|seed))&0xffffffff
        t ^= (t+(((t^(t>>7))*(61|t))&0xffffffff))&0xffffffff
        return ((t^(t>>14))&0xffffffff)/4294967296
    return rng

def train_tree(x,y,depth,rng,random_features=True):
    def grow(ids,level):
        n=len(ids); positives=int(y[ids].sum()); leaf=int(positives*2>=n)
        if level>=depth or positives in (0,n) or n<4: return leaf
        features=list(range(6))
        if random_features:
            for i in range(5,0,-1):
                j=int(rng()*(i+1)); features[i],features[j]=features[j],features[i]
            features=features[:2]
        best=None; impurity=2*positives*(n-positives)/n
        for f in features:
            order=ids[np.argsort(x[ids,f],kind='stable')]
            k=np.arange(1,n); lp=np.cumsum(y[order])[:-1]; rp=positives-lp
            scores=2*lp*(k-lp)/k+2*rp*(n-k-rp)/(n-k)
            valid=(k>=2)&(n-k>=2)&(x[order[:-1],f]!=x[order[1:],f])
            scores[~valid]=np.inf
            # Match JS strict-improvement scan and its 1e-12 tolerance.
            for pos in np.flatnonzero(scores<impurity-1e-12):
                if scores[pos]<impurity-1e-12:
                    impurity=float(scores[pos]); best=(f,(x[order[pos],f]+x[order[pos+1],f])/2)
        if best is None: return leaf
        f,t=best; mask=x[ids,f]<=t
        return (f,t,grow(ids[mask],level+1),grow(ids[~mask],level+1))
    return grow(np.arange(len(y)),0)

def vote(tree,x):
    while isinstance(tree,tuple):
        f,t,left,right=tree; tree=left if x[f]<=t else right
    return tree

class Forest:
    def __init__(self,trees=100,depth=8):
        if not 1<=trees<=500 or not 1<=depth<=30: raise ValueError('Forest: 1–500 trees, depth 1–30.')
        self.trees,self.depth=trees,depth
    def fit(self,x,y):
        x=np.asarray(x); y=np.asarray(y,dtype=int); rng=random(); self.forest=[]
        for _ in range(self.trees):
            ids=np.array([int(rng()*len(y)) for _ in y])
            self.forest.append(train_tree(x[ids],y[ids],self.depth,rng))
        return self
    def confidence(self,x):
        return np.array([sum(vote(t,row) for t in self.forest)/len(self.forest) for row in x])
    def predict(self,x): return self.confidence(x)>=.5
