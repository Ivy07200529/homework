"""Offline AI evaluation API: paired league, isolated games, resumable artifacts."""
import argparse
from datetime import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

import arena
from gomoku_game import GomokuGame

ROOT=Path(__file__).resolve().parent
VARIANTS={'baseline':'tactical_22.py','fast':'adaptive_fast.py',
          'minimax':'minimax_pvs.py','mcts':'mcts_uct.py'}


def save(path,data):
    path=Path(path)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def opening(n,index):
    c=n//2
    layouts=[[],[(c,c),(c+1,c+1)],[(c,c),(c,c+1)],
             [(c,c),(c,c+2)],[(c,c),(c+1,c)],[(c,c),(c-1,c+1)]]
    if not 0<=index<len(layouts):
        raise ValueError('Unknown opening index')
    return layouts[index]


def schedule(seconds=1.):
    games=[]
    for n,k in [(9,4),(15,5)]:
        for a,b in itertools.combinations(VARIANTS,2):
            for op in (0,1):
                for black,white in [(a,b),(b,a)]:
                    games.append(dict(group='round_robin',n=n,k=k,time=seconds,
                                      opening=op,black=black,white=white))
    for n,k in [(9,4),(15,5)]:
        for op in (2,3,4,5):
            for black,white in [('baseline','fast'),('fast','baseline')]:
                games.append(dict(group='fast_extra',n=n,k=k,time=seconds,
                                  opening=op,black=black,white=white))
    for number,g in enumerate(games,1):
        g.update(number=number,seed=2026101100+number)
    return games


def worker(spec_path,result_path):
    spec=json.loads(Path(spec_path).read_text(encoding='utf-8'))
    n,k=spec['n'],spec['k']
    random.seed(spec['seed'])
    game=GomokuGame(n,k)
    result=dict(spec,moves=[])
    engines={}
    for p,name in [(1,spec['black']),(2,spec['white'])]:
        try:
            cls,_=arena.load_ai(Path(spec['sources'][name]))
            engines[p]=cls(p,n,k)
            engines[p].seed=spec['seed']*10+p
        except Exception as exc:
            result.update(winner_player=3-p,winner=spec['white' if p==1 else 'black'],
                          reason=f'constructor_exception: {type(exc).__name__}: {exc}',move_count=0)
            save(result_path,result)
            return
    for move in opening(n,spec['opening']):
        p=game.current_player
        game.play(move)
        result['moves'].append(dict(player=p,move=move,preset=True,seconds=0,error=None))
    winner,reason=0,'draw'
    start=time.perf_counter()
    while not game.finished:
        p=game.current_player
        ai=engines[p]
        move,elapsed,error=arena.call_get_move(ai,game.board,game.last_move_of(3-p),spec['time'])
        # Match the written protocol strictly, including tuple and integer types.
        if not error and (not isinstance(move,tuple) or len(move)!=2 or any(type(v) is not int for v in move)):
            error='invalid_tuple'
        error=error or arena.validate_move(move,game.board)
        # Do not try to serialize an arbitrary invalid object returned by an AI.
        recorded_move=list(move) if isinstance(move,(list,tuple)) and all(type(v) is int for v in move) else repr(move)
        result['moves'].append(dict(player=p,move=recorded_move,seconds=elapsed,error=error,
            stats=getattr(ai,'last_stats',getattr(ai,'stats',{})) if not error else {}))
        if error:
            winner,reason=3-p,error
            break
        game.play(move)
        save(Path(result_path).with_name('current_game.json'),result)
    else:
        winner=game.winner
        reason='line_win' if winner else 'draw'
    result.update(winner_player=winner,winner=spec.get('black' if winner==1 else 'white') if winner else None,
                  reason=reason,move_count=len(game.history),duration_seconds=time.perf_counter()-start)
    save(result_path,result)


def verify_game(result):
    n,k=result['n'],result['k']
    board=[[0]*n for _ in range(n)]
    player,terminal,count=1,0,0
    for m in result['moves']:
        if m['error']:
            break
        assert not terminal and m['player']==player
        assert arena.validate_move(m['move'],board) is None
        r,c=m['move']
        board[r][c]=player
        count+=1
        if arena.check_win(board,r,c,player,k):
            terminal=player
        player=3-player
    if result['reason']=='line_win':
        assert terminal==result['winner_player']!=0
    elif result['reason']=='draw':
        assert not terminal and count==n*n
    assert result['move_count']==count
    return count


def play_isolated(spec,output,snapshot):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    job=output/'job.json'
    result_path=output/'game.json'
    save(job,spec)
    # A timed-out AI thread cannot survive into the next game: each game has
    # its own process, including independent engine instances and random seed.
    command=[sys.executable,'-X','utf8',str(Path(snapshot)/'ai_lab.py'),'worker',str(job),str(result_path)]
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    with (output/'worker.log').open('w',encoding='utf-8') as log:
        completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
            timeout=spec['n']**2*(spec['time']+.2)+30,creationflags=flags)
    if completed.returncode or not result_path.exists():
        raise RuntimeError(f'Worker failed; inspect {output / "worker.log"}')
    result=json.loads(result_path.read_text(encoding='utf-8'))
    result['verified_moves']=verify_game(result)
    save(result_path,result)
    return result


def statistics_for(games):
    names=sorted({g[c] for g in games for c in ('black','white')})
    result={}
    for name in names:
        subset=[g for g in games if name in (g['black'],g['white'])]
        moves=[m for g in subset for m in g['moves'] if not m.get('preset') and
               g['black' if m['player']==1 else 'white']==name]
        wins=sum(g['winner']==name for g in subset)
        draws=sum(g['winner'] is None for g in subset)
        result[name]=dict(games=len(subset),wins=wins,draws=draws,losses=len(subset)-wins-draws,
            score_rate=(wins+.5*draws)/len(subset),
            black_wins=sum(g['winner']==name and g['black']==name for g in subset),
            white_wins=sum(g['winner']==name and g['white']==name for g in subset),
            mean_seconds=statistics.mean(m['seconds'] for m in moves) if moves else None)
    return result


def summary(games):
    league=[g for g in games if g['group']=='round_robin']
    fast=[g for g in games if {g['black'],g['white']}=={'baseline','fast'}]
    pairs=[]
    for n,k in [(9,4),(15,5)]:
        for a,b in itertools.combinations(VARIANTS,2):
            subset=[g for g in league if g['n']==n and {g['black'],g['white']}=={a,b}]
            if subset:
                pairs.append(dict(n=n,k=k,a=a,b=b,results=statistics_for(subset)))
    return dict(round_robin=statistics_for(league),fast_all=statistics_for(fast),
                pairs=pairs,abnormal=[g['number'] for g in games if g['reason'] not in ('line_win','draw')])


def snapshot_sources(output,sources):
    snapshot=Path(output)/'sources'
    snapshot.mkdir(parents=True)
    hashes={}
    resolved={}
    for name,path in sources.items():
        dest=snapshot/f'{name}.py'
        shutil.copy2(path,dest)
        resolved[name]=str(dest.resolve())
    for name in ['ai_lab.py','arena.py','gomoku_game.py']:
        shutil.copy2(ROOT/name,snapshot/name)
    for file in snapshot.glob('*.py'):
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    return snapshot,resolved,hashes


def run_league(seconds=1.,resume=None):
    if resume:
        output=Path(resume).resolve()
        state=json.loads((output/'results.json').read_text(encoding='utf-8'))
        snapshot=output/'sources'
        for name,digest in state['source_sha256'].items():
            assert hashlib.sha256((snapshot/name).read_bytes()).hexdigest()==digest
    else:
        output=ROOT/'experiments'/datetime.now().strftime('enhancements_%Y%m%d_%H%M%S')
        sources={name:ROOT/'ai_variants'/file for name,file in VARIANTS.items()}
        snapshot,paths,hashes=snapshot_sources(output,sources)
        state=dict(status='running',schedule=schedule(seconds),sources=paths,source_sha256=hashes,games=[])
        save(output/'results.json',state)
    print(f'OUTPUT {output}',flush=True)
    for task in state['schedule'][len(state['games']):]:
        spec=dict(task,sources=state['sources'])
        print(f'START {task["number"]}/64 {task["n"]} K={task["k"]} {task["black"]}/{task["white"]} opening={task["opening"]}',flush=True)
        result=play_isolated(spec,output/f'game_{task["number"]:02}',snapshot)
        state['games'].append(result)
        state['summary']=summary(state['games'])
        save(output/'results.json',state)
        print(f'FINISH {task["number"]}/64 winner={result["winner"]} moves={result["move_count"]} reason={result["reason"]}',flush=True)
    state.update(status='complete',verified_moves=sum(g['verified_moves'] for g in state['games']))
    save(output/'results.json',state)
    save(output/'summary.json',state['summary'])
    print(json.dumps(state['summary'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    league=sub.add_parser('league')
    league.add_argument('--time',type=float,default=1.)
    league.add_argument('--resume',type=Path)
    child=sub.add_parser('worker')
    child.add_argument('spec',type=Path)
    child.add_argument('result',type=Path)
    args=parser.parse_args()
    if args.command=='worker':
        worker(args.spec,args.result)
    else:
        if not math.isfinite(args.time) or args.time<=0:
            parser.error('--time must be finite and positive')
        run_league(args.time,args.resume)
