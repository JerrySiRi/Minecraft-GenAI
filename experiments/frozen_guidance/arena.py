"""Small real-Minecraft development fixtures; reset is NOT a full snapshot.

Command reconstruction does not restore JVM RNG, entity AI or mining controller
internals. Never advertise this backend as exact shared-state branching.
"""
import hashlib
import json
from pathlib import Path
import random
import copy
import numpy as np

TASK_TEXT = {'mine_oak':'Mine one oak log using the wooden axe. Breaking the block is sufficient; pickup is not required.',
             'kill_sheep':'Kill the sheep using the iron sword.',
             'collect_dirt':'Mine and collect four new dirt blocks.'}


def layout_id(task,seed):
    rng=random.Random(seed)
    return (task,rng.choice([-1.5,-.5,.5,1.5,2.5]),rng.choice([-20.,0.,20.]))


def jsonable(x):
    if isinstance(x, dict): return {str(k):jsonable(v) for k,v in x.items() if k not in {'pov','rgb','image'}}
    if isinstance(x, (list,tuple)): return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    return x


class Arena:
    exact_restore = False
    restore_scope = 'command_reconstruction_with_prefix_replay_not_full_state_restore'

    def __init__(self, task, seed, output):
        from minestudio.simulator import MinecraftSim
        from experiments.effect_control.runtime import prepare_runtime
        prepare_runtime()
        self.task, self.seed, self.output = task, seed, Path(output)
        self.world_seed=seed
        self.sim = MinecraftSim(action_type='env', obs_size=(640,360), seed=seed)
        self.sim.reset()
        self.prefix=[]

    def reset(self, seed=None):
        if seed is not None: self.seed=seed
        sim=self.sim
        # Layout-only variation, independent of the policy. The game RNG is not reset.
        _,x,yaw=layout_id(self.task,self.seed)
        pitch=10. if self.task=='kill_sheep' else 0.
        commands=['/gamerule sendCommandFeedback false','/gamemode spectator @p',
                  '/tp @p 0.5 110 0.5','/forceload add -8 -8 8 8']
        for cmd in commands: sim.env.execute_cmd(cmd)
        for _ in range(20): sim.env.step(sim.env.action_space.no_op())
        commands=['/gamerule doDaylightCycle false','/gamerule doWeatherCycle false',
                  '/gamerule doMobSpawning false','/gamerule randomTickSpeed 0',
                  '/time set 1000','/weather clear','/difficulty peaceful',
                  '/kill @e[type=!player]','/clear @p',
                  '/fill -8 94 -8 8 110 8 minecraft:air',
                  '/fill -8 94 -8 8 99 8 minecraft:stone',
                  '/effect give @p minecraft:instant_health 1 10',
                  '/effect give @p minecraft:saturation 1 10',
                  f'/tp @p {x} 100 0.5 {yaw} {pitch}']
        if self.task=='mine_oak':
            commands += ['/fill 0 100 3 0 103 3 minecraft:oak_log',
                         '/replaceitem entity @p hotbar.0 minecraft:wooden_axe 1']
        elif self.task=='kill_sheep':
            commands += ['/fill -5 100 -3 5 101 -3 minecraft:oak_fence',
                         '/fill -5 100 7 5 101 7 minecraft:oak_fence',
                         '/fill -5 100 -3 -5 101 7 minecraft:oak_fence',
                         '/fill 5 100 -3 5 101 7 minecraft:oak_fence',
                         '/replaceitem entity @p hotbar.0 minecraft:iron_sword 1']
        else:
            commands += ['/fill -2 99 2 3 99 3 minecraft:dirt',
                         '/replaceitem entity @p hotbar.0 minecraft:wooden_shovel 1',
                         f'/tp @p {x} 100 0.5 {yaw} 60']
        commands += ['/gamemode survival @p']
        for cmd in commands: sim.env.execute_cmd(cmd)
        action=sim.env.action_space.no_op(); action['hotbar.1']=1
        sim.env.step(action)
        for _ in range(240): sim.env.step(sim.env.action_space.no_op())
        if self.task=='kill_sheep':
            sim.env.execute_cmd('/summon minecraft:sheep 0.5 100 3.5 {Tags:["guidance_target"],PersistenceRequired:1b}')
            # Entity spawn packets can lag the command acknowledgement. This is
            # setup time, excluded from the task budget; entity RNG remains live.
            for _ in range(20): sim.env.step(sim.env.action_space.no_op())
        self.prefix=[]; self.step_index=0
        self.obs,self.info=self._step_raw(sim.env.action_space.no_op())
        position=self.info.get('player_pos',{})
        expected={'x':x,'y':100.,'z':.5,'yaw':yaw,'pitch':60. if self.task=='collect_dirt' else pitch}
        if any(k not in position or abs(float(position[k])-v)>.15 for k,v in expected.items()):
            raise RuntimeError(f'Arena spawn verification failed: expected {expected}, got {position}')
        if self.task=='mine_oak':
            from experiments.effect_control.env_factory import read_telemetry
            blocks=read_telemetry(self.info,require_blocks=True).blocks
            if any(blocks.get((0,y,3))!='oak_log' for y in range(100,104)):
                raise RuntimeError('Arena oak column verification failed')
        self.baseline=jsonable(self.info)
        self.previous_position=dict(self.info.get('player_pos',{}))
        self.history=[self.obs['image'].copy()]
        self.executed=[]
        return self.obs,self.info

    def _step_raw(self, action):
        from experiments.effect_control.env_factory import VOXEL_BOUNDS
        action={**self.sim.env.action_space.no_op(),**action,'voxels':list(VOXEL_BOUNDS)}
        action['camera']=np.asarray(action['camera'],dtype=np.float32)
        self.sim.info={}
        obs,_,terminated,truncated,info=self.sim.step(action)
        info['effect_control_voxel_bounds']=list(VOXEL_BOUNDS)
        self.terminated=terminated or truncated
        return obs,info

    def step(self, action):
        self.obs,self.info=self._step_raw(action)
        self.step_index+=1; self.prefix.append(jsonable(action))
        self.history.append(self.obs['image'].copy())
        self.history=self.history[-16:]
        return self.obs,self.info

    def score(self):
        def delta(key,item):
            current=self.info.get(key); baseline=self.baseline.get(key)
            if not isinstance(current,dict) or not isinstance(baseline,dict):
                raise ValueError(f'Missing evaluator counter {key}')
            return current.get(item,current.get('minecraft:'+item,0))-baseline.get(item,baseline.get('minecraft:'+item,0))
        mined=delta('mine_block','oak_log' if self.task=='mine_oak' else 'dirt')
        if self.task=='mine_oak':
            progress=mined; success=mined>=1
        elif self.task=='kill_sheep':
            progress=delta('kill_entity','sheep'); success=progress>=1
        else:
            from experiments.effect_control.tasks.evaluators import inventory_counts
            gain=inventory_counts(self.info['inventory']).get('dirt',0)-inventory_counts(self.baseline['inventory']).get('dirt',0)
            progress=max(0,min(mined,delta('pickup','dirt'),gain)); success=progress>=4
        p=self.info.get('player_pos',{}); prev=self.previous_position
        stop=None
        if all(k in p for k in ('x','y','z')):
            if not (-8<=p['x']<9 and -8<=p['z']<9) or p['y']<94: stop='arena_exit'
            if prev and sum((p[k]-prev[k])**2 for k in ('x','y','z'))>256: stop='unexpected_relocation'
        self.previous_position=dict(p)
        deaths=self.info.get('custom',{}).get('deaths',0)-self.baseline.get('custom',{}).get('deaths',0)
        if deaths>0 or self.info.get('health',20)<=0: stop='death'
        if self.terminated: stop='environment_terminated'
        return {'success':bool(success),'progress':float(progress),'stop':stop,'ticks':self.step_index}

    def signature(self):
        fields={k:jsonable(self.info.get(k)) for k in ('player_pos','inventory','equipped_items','voxels','health','food_level','mobs','isGuiOpen')}
        return {'observable_sha256':hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest(),
                'rgb_sha256':hashlib.sha256(self.obs['image'].tobytes()).hexdigest(),
                'fields':fields,'exact_restore':False,'scope':self.restore_scope}

    def snapshot(self):
        return {'seed':self.seed,'prefix':copy.deepcopy(self.prefix),'signature':self.signature(),
                'executed_history':copy.deepcopy(self.executed)}

    def restore(self,snapshot):
        self.reset(snapshot['seed'])
        for action in snapshot['prefix']: self.step(action)
        self.executed=copy.deepcopy(snapshot.get('executed_history',[]))
        return self.signature()

    def close(self): self.sim.close()
