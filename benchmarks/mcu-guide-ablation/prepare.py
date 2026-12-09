"""Create a shared world snapshot, without loading a policy."""
import json
import sys
from pathlib import Path
import yaml
from minestudio.simulator import MinecraftSim
from minestudio.simulator.entry import CameraConfig
from experiments.effect_control.evaluation.runner import EpisodeRecorder
from experiments.effect_control.replication.mcu_subset import select_and_restore
from experiments.effect_control.replication.mcu_subset_protocol import CONFIG_DIR
from experiments.effect_control.runtime import prepare_runtime

def main():
    row=json.loads(Path(sys.argv[1]).read_bytes())
    scenes=Path(sys.argv[2])
    rec=EpisodeRecorder(Path(sys.argv[3]))
    prepare_runtime()
    env=MinecraftSim(action_type='env',seed=row['candidate_seed'],obs_size=(128,128),
                     render_size=(640,360),camera_config=CameraConfig())
    try:
        _,scene=select_and_restore(env,row,scenes,yaml.safe_load((CONFIG_DIR/(row['task']+'.yaml')).read_text()),rec)
        rec.write_json('result.json',{'status':'completed','success':True,'scope':'initialization_only','world_seed':scene['world_seed']})
    finally:
        env.close()

if __name__=='__main__':
    main()
