"""CPU-only decision-point PPO on a reduced-order noisy placement model; transfer requires full MuJoCo review."""
from prepare import *
import psutil
P=D/'wrist_bandit'
if __name__=='__main__' and '--detach' in sys.argv:
    P.mkdir(exist_ok=False)
    print(launch_detached([sys.executable,'-B','-u',str(D/'probe.py')],P/'train.log',ROOT));sys.exit()
def guard():
    import ctypes
    q=ctypes.c_void_p()
    assert ctypes.WinDLL('nvcuda.dll').cuCtxGetCurrent(ctypes.byref(q)) in [0,3] and not q.value
    assert shutil.disk_usage(D).free>12*2**30
    for i in range(80):
        if psutil.virtual_memory().available>1500*2**20 and read(D/'status.json')['temp']<84 and psutil.cpu_percent(0.4)<89:return
        time.sleep(10)
    raise RuntimeError('bounded resource wait')
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
g=lock(P/'train.lock')
guard()
import torch,gymnasium as gym,numpy as np
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import set_random_seed
guard()
seed=161216;set_random_seed(seed,using_cuda=False)
M=np.array([[.0068,-.0003],[-.003,-.0094]])
class Align(gym.Env):
    action_space=gym.spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
    observation_space=gym.spaces.Box(-5.,5.,shape=(2,),dtype=np.float32)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);r=self.np_random
        self.d=r.uniform(-22.,22.,size=2)
        self.obs=(10*(M@self.d+r.normal(0,[.005,.003]))).astype('f')
        return self.obs,{}
    def step(self,a):
        r=self.np_random
        e=self.d+r.uniform(.68,1.06)*20*a+r.normal(0,1.6,2)
        reward=(self.d@self.d-e@e)/200.-.10*(a@a)
        return self.obs,float(reward),True,False,{}
args=dict(seed=seed,device='cpu',learning_rate=.002,n_steps=128,batch_size=128,n_epochs=6,gamma=0.,ent_coef=.0001,policy_kwargs=dict(net_arch=[32,32],log_std_init=-.6))
save(P/'run.json',dict(args=args,bound_mm=20,envs=4,train='one-step surrogate, uniform error +-22mm. IK gain 0.68..1.06 plus noise. No task labels or expert actions.',matrix=M.tolist(),time=now(),sha=sha(D/'probe.py'),steps=32768))
env=DummyVecEnv([Align for i in range(4)])
model=PPO('MlpPolicy',env,**args)
rng=np.random.default_rng(seed+1)
x=rng.uniform(-22,22,(4096,2));x=x[(x[:,0]<-6)|(abs(x[:,1])>12)]
y=10*(x@M.T+rng.normal(0,[.005,.003],x.shape));best=np.inf
for step in range(8192,32769,8192):
    guard()
    model.learn(8192,reset_num_timesteps=False)
    assert not torch.cuda.is_initialized()
    a=model.predict(y.astype('f'),deterministic=True)[0]
    err=np.linalg.norm(x+.87*20*a,axis=1)
    report=dict(step=step,before=float(np.linalg.norm(x,axis=1).mean()),after=float(err.mean()),time=now())
    print(report,flush=True)
    with (P/'eval_dev.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
    model.save(P/f'policy_{step}.zip')
    torch.save(dict(torch=torch.get_rng_state(),np=np.random.get_state(),rng=random.getstate(),envs=[q.np_random.bit_generator.state for q in env.envs]),P/f'rng_{step}.pt')
    if report['after']<best:best=report['after'];chosen=step
assert best<10
shutil.copyfile(P/f'policy_{chosen}.zip',P/'best.zip')
save(P/'best.json',dict(step=chosen,mean_mm=best,scope='synthetic wrist residual ONLY',sha=sha(P/'best.zip'),time=now()))
env.close()
