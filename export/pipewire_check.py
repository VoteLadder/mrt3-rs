"""Physical-device-free live CPAL test with private PipeWire sockets and policy."""
import argparse, os, subprocess as sp, time, tempfile, signal
from pathlib import Path
import numpy as np
import soundfile as sf

ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--model',action='store_true');a=ap.parse_args()
out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
rt=Path(tempfile.mkdtemp(prefix='pw-',dir=os.environ['TMPDIR']))
# Keep the Unix socket path short. All clients use the same private runtime.
env=dict(os.environ, XDG_RUNTIME_DIR=str(rt),PIPEWIRE_RUNTIME_DIR=str(rt),PIPEWIRE_REMOTE='pipewire-0',XDG_STATE_HOME=str(rt),XDG_CONFIG_HOME=str(rt),MRT3_PRIVATE_GRAPH='yes')
conf=rt/'alsa.conf'
conf.write_text('''</usr/share/alsa/alsa.conf>
pcm.mrt_in { type pipewire capture_node "mrt_source" hint { show on description "MRT input" } }
pcm.mrt_out { type pipewire playback_node "mrt_sink" hint { show on description "MRT output" } }
''')
env['ALSA_CONFIG_PATH']=str(conf)
children=[]
def run(label,*args):
    log=(out/(label+'.log')).open('w');p=sp.Popen(args,env=env,stdout=log,stderr=sp.STDOUT,stdin=sp.PIPE);children.append(p);return p
def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try: p.wait(timeout=4)
        except sp.TimeoutExpired: p.kill();p.wait()
def links():return sp.check_output(['pw-link','-l'],env=env,text=True,timeout=4)
try:
    core=run('core','pipewire');time.sleep(.45);assert core.poll() is None and (rt/'pipewire-0').is_socket(), rt
    # policy.conf only: no hardware monitors, ALSA devices, bluetooth or camera
    manager=run('policy','wireplumber','-c','policy.conf');time.sleep(.55);assert manager.poll() is None
    for name,src,sink in [('input','mrt_source','mrt_player'),('output','mrt_record','mrt_sink')]:
        run(name,'pw-loopback','-n',name,'--capture-props',f'media.class=Audio/Sink node.name={sink} node.virtual=true audio.position=[ FL FR ]','--playback-props',f'media.class=Audio/Source node.name={src} node.virtual=true audio.position=[ FL FR ]')
    time.sleep(.65)
    ports=sp.check_output(['pw-link','-o'],env=env,text=True,timeout=4);print(ports,flush=True);assert 'mrt_source' in ports and 'alsa_input.' not in ports
    args=['target/release/mrt3','--live','--input-device','mrt_in','--output-device','mrt_out','--seconds','14','--benchmark','--trace',str(out/'live.csv')] if a.model else ['target/release/examples/duplex_check']
    app=run('app',*args)
    deadline=time.monotonic()+100
    while 'Running. Commands' not in (out/'app.log').read_text():
        if app.poll() is not None or time.monotonic()>deadline:raise RuntimeError((out/'app.log').read_text()[-600:])
        time.sleep(.05)
    rec=run('rec','pw-record','--target=mrt_record','--channels=2','--rate=48000',str(out/'record.wav'))
    player=run('play','pw-play','--target=mrt_player','tests/fixtures/input_10s.wav')
    time.sleep(1.2);graph=links();print(graph,flush=True);(out/'graph.txt').write_text(graph)
    if a.model:
        assert app.stdin is not None
        app.stdin.write(b'+\nrole drums\nprompt tight jazz drums\n');app.stdin.flush();time.sleep(4);app.stdin.write(b'-\n');app.stdin.flush()
    rc=app.wait(timeout=22);stop(rec);log=(out/'app.log').read_text();print(log[-530:]);assert rc==0 and 'device_errors=0' in log
    data,rate=sf.read(out/'record.wav',always_2d=True); peak=np.max(abs(data));print('recorded',data.shape,rate,'peak',peak)
    assert rate==48000 and data.shape[1]==2 and len(data)>rate*3 and np.isfinite(data).all() and peak>.001
    if a.model:assert 'role=drums' in log and 'prompt_updates=1' in log and 'offset_ms=5' in log
finally:
    for p in children[::-1]:stop(p)
