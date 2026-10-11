"""Offline parameter iteration; emits standalone AIs and never rewrites the entry AI."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import shutil

import ai_lab

ROOT=Path(__file__).resolve().parent
DEFAULTS=dict(max_depth=10,root_width=32,inner_width=14,weight_base=12,
              attack_weight=10,defense_weight=12,forcing_depth=9,
              forcing_fraction=.12,screen_fraction=.22,extensions=6)
RANGES=dict(max_depth=(2,16),root_width=(6,48),inner_width=(4,24),weight_base=(6,18),
            attack_weight=(4,20),defense_weight=(4,24),forcing_depth=(3,13),
            forcing_fraction=(.02,.2),screen_fraction=(.05,.3),extensions=(0,8))


def validate_config(config):
    if set(config)!=set(DEFAULTS):
        raise ValueError('Config keys must exactly match DEFAULTS')
    for name,value in config.items():
        lo,hi=RANGES[name]
        expected=int if type(DEFAULTS[name]) is int else float
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f'Invalid numeric parameter {name}')
        if expected is int and type(value) is not int:
            raise ValueError(f'{name} must be an integer')
        if not lo<=value<=hi:
            raise ValueError(f'{name} must be in [{lo}, {hi}]')
    if config['inner_width']>config['root_width']:
        raise ValueError('inner_width must not exceed root_width')
    return dict(config)


def generate_candidate(source,config,path,name='Tunable Minimax'):
    config=validate_config(config)
    if Path(path).resolve()==(ROOT/'gomoku_ai.py').resolve() or Path(path).exists():
        raise ValueError('Candidate output must be a new file outside the formal entry')
    replacements={
        'NAME = "Local Search AI"':f'NAME = {name!r}',
        'ENGINE_VERSION = "2.2"':'ENGINE_VERSION = "2.2-parameterized.1"',
        'self.max_depth = 10':'self.max_depth = SEARCH_CONFIG["max_depth"]',
        '12 ** (i - 1)':'SEARCH_CONFIG["weight_base"] ** (i - 1)',
        'ranked[:32 if root else 14]':'ranked[:SEARCH_CONFIG["root_width"] if root else SEARCH_CONFIG["inner_width"]]',
        'attack * 10 + defense * 12':'attack * SEARCH_CONFIG["attack_weight"] + defense * SEARCH_CONFIG["defense_weight"]',
        'self._try_forcing(3 - self.player_id, 9, duration * .12)':'self._try_forcing(3 - self.player_id, SEARCH_CONFIG["forcing_depth"], duration * SEARCH_CONFIG["forcing_fraction"])',
        'self._try_forcing(self.player_id, 9, duration * .12)':'self._try_forcing(self.player_id, SEARCH_CONFIG["forcing_depth"], duration * SEARCH_CONFIG["forcing_fraction"])',
        'self._screen_root(candidates, duration * .22)':'self._screen_root(candidates, duration * SEARCH_CONFIG["screen_fraction"])',
        'self._forcing_line(enemy, 9, stop_at)':'self._forcing_line(enemy, SEARCH_CONFIG["forcing_depth"], stop_at)',
        'extensions=6':'extensions=SEARCH_CONFIG["extensions"]',
    }
    for old,new in replacements.items():
        if source.count(old)!=1:
            raise ValueError(f'Unsupported base version or ambiguous source anchor: {old}')
        source=source.replace(old,new)
    generated='# Standalone local AI. Parameters are fixed during each game.\n'
    generated+='SEARCH_CONFIG = '+repr(config)+'\n'+source
    compile(generated,str(path),'exec')
    Path(path).write_text(generated,encoding='utf-8')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mutate(config,rng,seen):
    for _ in range(1000):
        candidate=dict(config)
        for key in rng.sample(list(DEFAULTS),2):
            lo,hi=RANGES[key]
            step=.02 if isinstance(DEFAULTS[key],float) else 2
            candidate[key]=max(lo,min(hi,candidate[key]+rng.choice([-1,1])*step))
            if isinstance(DEFAULTS[key],float):
                candidate[key]=round(candidate[key],3)
        try:
            validate_config(candidate)
        except ValueError:
            continue
        identity=json.dumps(candidate,sort_keys=True)
        if identity not in seen:
            seen.add(identity)
            return candidate
    raise RuntimeError('Cannot generate distinct valid candidates')


def evaluate(candidate,incumbent,output,snapshot,seconds,opening_id,seed):
    games=[]
    for n,k in [(9,4),(15,5)]:
        for black,white in [('candidate','incumbent'),('incumbent','candidate')]:
            number=len(games)+1
            spec=dict(group='tuning',n=n,k=k,time=seconds,opening=opening_id,
                      black=black,white=white,number=number,seed=seed+number,
                      sources={'candidate':str(Path(candidate).resolve()),'incumbent':str(Path(incumbent).resolve())})
            result=ai_lab.play_isolated(spec,Path(output)/f'game_{number}',snapshot)
            games.append(result)
            print(f'  GAME {number}/4 {n} K={k}: {result["winner"]}; {result["move_count"]} moves',flush=True)
    stats=ai_lab.statistics_for(games)
    failures=[g for g in games if g['reason'] not in ('line_win','draw')]
    score=dict(stats['candidate'],protocol_failures=len(failures),
               worst_config_rate=min(sum((g['winner']=='candidate')+.5*(g['winner'] is None)
                                        for g in games if g['n']==n)/2 for n in [9,15]))
    ai_lab.save(Path(output)/'evaluation.json',dict(games=games,score=score))
    return score


def passes_gate(training,validation):
    return (training['score_rate']>.5 and validation['score_rate']>.5
            and training['protocol_failures']==validation['protocol_failures']==0
            and training['worst_config_rate']>=.5 and validation['worst_config_rate']>=.5)


def iterate(rounds=1,candidates=2,seconds=1.,seed=20261011):
    if not 1<=rounds<=20 or not 1<=candidates<=20 or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('rounds/candidates must be 1..20 and time finite and positive')
    output=ROOT/'experiments'/datetime.now().strftime('iteration_%Y%m%d_%H%M%S')
    snapshot,_,hashes=ai_lab.snapshot_sources(output,{})
    base=(ROOT/'gomoku_ai.py').read_bytes()
    (snapshot/'base_22.py').write_bytes(base)
    shutil.copy2(__file__,snapshot/'self_improve.py')
    source=base.decode('utf-8').replace('\r\n','\n')
    config=dict(DEFAULTS)
    champion=output/'champion_initial.py'
    generate_candidate(source,config,champion,'Initial parameterized 2.2')
    state=dict(status='running',seed=seed,time_limit=seconds,planned_rounds=rounds,
               candidates_per_round=candidates,training_opening=0,validation_opening=1,
               base_sha256=hashlib.sha256(base).hexdigest(),
               snapshot_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob('*.py')},
               current_config=config,champion=str(champion),rounds=[])
    ai_lab.save(output/'iteration.json',state)
    print(f'OUTPUT {output}',flush=True)
    rng=random.Random(seed)
    seen={json.dumps(config,sort_keys=True)}
    for generation in range(1,rounds+1):
        trials=[]
        folder=output/f'round_{generation:02}'
        folder.mkdir()
        for index in range(candidates):
            params=mutate(config,rng,seen)
            file=folder/f'candidate_{index+1}.py'
            digest=generate_candidate(source,params,file,f'Iteration {generation} candidate {index+1}')
            print(f'ROUND {generation} CANDIDATE {index+1}: {params}',flush=True)
            score=evaluate(file,champion,folder/f'train_{index+1}',snapshot,seconds,0,seed+generation*100)
            trials.append(dict(path=str(file),sha256=digest,config=params,training=score))
            ai_lab.save(folder/'candidates.json',trials)
        # No timing tie-break: prefer robust results, then stable generation order.
        finalist=max(trials,key=lambda t:(-t['training']['protocol_failures'],
                     t['training']['score_rate'],t['training']['worst_config_rate']))
        print(f'VALIDATE ROUND {generation}: {Path(finalist["path"]).name}',flush=True)
        validation=evaluate(finalist['path'],champion,folder/'validation',snapshot,seconds,1,seed+generation*100+50)
        promoted=passes_gate(finalist['training'],validation)
        if promoted:
            champion=Path(finalist['path'])
            config=dict(finalist['config'])
        state['rounds'].append(dict(generation=generation,candidates=trials,finalist=finalist['path'],
                                   validation=validation,promoted=promoted))
        state.update(current_config=config,champion=str(champion))
        ai_lab.save(output/'iteration.json',state)
        print(f'ROUND {generation} promoted={promoted}',flush=True)
    print('FINAL AUDIT: a third opening, not used for selection',flush=True)
    state['audit']=evaluate(champion,output/'champion_initial.py',output/'audit',snapshot,seconds,2,seed+9000)
    shutil.copy2(champion,output/'champion.py')
    ai_lab.save(output/'champion_config.json',config)
    state.update(status='complete',champion_sha256=hashlib.sha256((output/'champion.py').read_bytes()).hexdigest())
    assert (ROOT/'gomoku_ai.py').read_bytes()==base
    ai_lab.save(output/'iteration.json',state)
    print(f'COMPLETE champion={output / "champion.py"}',flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    export=sub.add_parser('export')
    export.add_argument('--config',type=Path,required=True)
    export.add_argument('--out',type=Path,required=True)
    tune=sub.add_parser('iterate')
    tune.add_argument('--rounds',type=int,default=1)
    tune.add_argument('--candidates',type=int,default=2)
    tune.add_argument('--time',type=float,default=1.)
    tune.add_argument('--seed',type=int,default=20261011)
    args=parser.parse_args()
    if args.command=='export':
        destination=args.out.resolve()
        if destination==(ROOT/'gomoku_ai.py').resolve() or destination.exists():
            parser.error('Export requires a new path; existing files are preserved')
        config=json.loads(args.config.read_text(encoding='utf-8'))
        generate_candidate((ROOT/'gomoku_ai.py').read_text(encoding='utf-8'),config,destination)
    else:
        iterate(args.rounds,args.candidates,args.time,args.seed)
