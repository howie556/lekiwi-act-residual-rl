"""Bounded replay and per-world n-step returns, never crossing episode boundaries."""
from collections import deque
import numpy as np,torch
class Replay:
 def __init__(self,capacity=50000):self.items=[];self.capacity=capacity;self.pointer=0
 def __len__(self):return len(self.items)
 def add(self,*transition):
  if len(self.items)<self.capacity:self.items.append(tuple(transition))
  else:self.items[self.pointer]=tuple(transition)
  self.pointer=(self.pointer+1)%self.capacity
 def sample(self,n,rng):
  rows=[self.items[i] for i in rng.integers(len(self.items),size=n)];s,a,r,ns,d=zip(*rows)
  return {'state':{'observation.state':torch.tensor(np.stack(s),dtype=torch.float32)},'action':torch.tensor(np.stack(a),dtype=torch.float32),'reward':torch.tensor(r,dtype=torch.float32),'next_state':{'observation.state':torch.tensor(np.stack(ns),dtype=torch.float32)},'done':torch.tensor(d,dtype=torch.float32)}
class NStep:
 def __init__(self,replay,n=3,gamma=.99):self.replay=replay;self.n=n;self.gamma=gamma;self.pending=deque()
 def push(self,s,a,r,ns,done):
  self.pending.append((s.copy(),a.copy(),float(r),ns.copy(),bool(done)))
  if len(self.pending)>=self.n:self.emit()
  if done:
   while self.pending:self.emit()
 def emit(self):
  rows=list(self.pending)[:self.n];reward=sum(self.gamma**i*t[2] for i,t in enumerate(rows));first=rows[0];last=rows[-1];self.replay.add(first[0],first[1],reward,last[3],last[4]);self.pending.popleft()
