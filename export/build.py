"""Export local CUDA executables and row-major persistent PJRT input buffers."""
import argparse
import json
import time
import numpy as np
import soundfile as sf
from codec import jax, jnp, sl, encoder, weights, ROOT, CHECKPOINT, chunks, spectrostream
from magenta_rt.jax import model, depthformer, system
from magenta_rt.config import ROLE_NAMES
from reference import block,CFG

# Keep the original seeded Gumbel sequence and top-k tie policy. Only the 1024
# legal logits at this depth can win. Avoid sorting all 12294 vocabulary slots.
def fast_sample(logits, *,temperature, top_k,top_p,rng_key,classifier_free_guidance_scale,classifier_free_guidance_arity,valid_range):
    assert top_p is None and not classifier_free_guidance_arity and classifier_free_guidance_scale is None
    lo,hi=valid_range
    def choose(v):
        a=v[...,lo:hi]
        cutoff=jax.lax.top_k(a,30)[0][...,-1:]
        g=jax.random.gumbel(rng_key[0],v.shape,dtype=v.dtype)[...,lo:hi]
        return lo+jnp.argmax(jnp.where(a>=cutoff,a+temperature.reshape(1,1,1)*g,-jnp.inf),axis=-1)
    return logits.apply_values(choose).mask_invalid()

def sampler(compact,fast,levels=12,transpose=False):
    import dataclasses
    exp=model.get_model_class('mrt3_base')()
    cfg=spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(rvq_truncation_level=levels)
    df=exp.depthformer_config()
    df=dataclasses.replace(df,decoder=dataclasses.replace(df.decoder,num_codebooks=levels))
    net=system.MagentaRTSampler.Config(depthformer=df,spectrostream=cfg).make()
    p=weights(CHECKPOINT,compact=compact)
    rngs={'params':jax.random.PRNGKey(42),'random':jax.random.PRNGKey(0)}
    def init(p):
        return net.apply(p,1,jax.ShapeDtypeStruct((24,),jnp.int32),constants={},training=False,rngs=rngs,method=net.get_initial_state)
    s=jax.jit(init)(p)
    # Weight reordering is done once at export; XLA can fold these views into GEMV.
    def reorder(key,w,inverse=False):
        name=jax.tree_util.keystr(key)
        if 'depthformer' not in name or 'kernel' not in name or w.size<65536: return w
        if w.ndim==2: return w.T
        if w.ndim==3:
            if 'output_projection' in name: return w
            return w.transpose(2,0,1) if inverse else w.transpose(1,2,0)
        return w
    if transpose: p=jax.tree_util.tree_map_with_path(reorder,p)
    if fast: depthformer._sample_categorical_with_temperature=fast_sample
    def step(p,s,x):
        constants={'temperature':jnp.array([1.0]),'top_k':jnp.array([30],jnp.int32)}
        if transpose: p=jax.tree_util.tree_map_with_path(lambda k,w:reorder(k,w,True),p)
        y,s,_=net.apply(p,x=sl.Sequence.from_values(x.reshape(1,1,24)),state=s,constants=constants,training=False,rngs=rngs,method=net.step_with_emits)
        # Diagnostic tokens follow the PCM in one D2H transfer.
        codes=(s[0][1].values.reshape(levels)-6)%1024
        codes=jnp.pad(codes,(0,12-levels),constant_values=-1)
        return jnp.concatenate([y.values.reshape(3840),codes.astype(jnp.int16)]),s
    return p,s,step

def export(path,inputs,example):
    path.mkdir(exist_ok=True,parents=True)
    p,s,step=inputs
    args=(p,s,example)
    t=time.monotonic()
    fn=jax.jit(step,keep_unused=True,donate_argnums=(1,)).lower(*args).compile()
    print(path.name,'compiled in',round(time.monotonic()-t,2),'seconds')
    # Use a distinct state for compilation/warmup; the GPU may alias outputs.
    def copy(s): return jax.tree.map(lambda x:jax.device_put(np.array(x,copy=True)),s)
    y,ns=fn(p,copy(s),example);jax.block_until_ready((y,ns))
    def info(x):return (x.dtype.name,list(x.shape))
    assert list(map(info,jax.tree.leaves(ns)))==list(map(info,jax.tree.leaves(s)))
    binary=fn.runtime_executable()
    blob=binary.client.serialize_executable(binary)
    print('executable',len(blob),blob[:24],'vars',len(jax.tree.leaves(args)),len(jax.tree.leaves(ns)))
    (path/'program.bin').write_bytes(blob)
    from unwrap import pjrt
    (path/'pjrt.bin').write_bytes(pjrt(blob))
    (path/'donate').write_text('1\n')
    tensors=[]
    with (path/'buffers.bin').open('wb') as f:
        for key,x in jax.tree_util.tree_flatten_with_path((p,s))[0]:
            arr=np.asarray(x); raw=arr.tobytes('C'); dtype,shape=info(arr)
            tensors.append(dict(name=jax.tree_util.keystr(key),dtype=dtype,shape=shape,nbytes=len(raw)))
            f.write(raw)
    meta=dict(parameters=len(jax.tree.leaves(p)),state=len(jax.tree.leaves(s)),input=info(example),output=info(y),buffers=tensors)
    (path/'shapes.json').write_text(json.dumps(meta,indent=2)+'\n')
    with (path/'layout.txt').open('w') as f:
        print('MRT3X1',meta['parameters'],meta['state'],example.nbytes,y.nbytes,file=f)
        for t in tensors:
            print(t['dtype'],t['nbytes'],len(t['shape']),*t['shape'],file=f)
    return p,copy(s),fn

def half_convolutions():
    """Use tensor cores for float32 codec convolutions only. Leave STFT,
    normalization, residual streams, quantization and attention untouched.
    Return original dtype to the upstream layers and recurrent state.
    """
    conv = jax.lax.conv_general_dilated
    def mixed(lhs, rhs, *args, **kwargs):
        if lhs.dtype == rhs.dtype == jnp.float32 and lhs.ndim==4:
            return conv(lhs.astype(jnp.float16),rhs.astype(jnp.float16),*args,**kwargs).astype(jnp.float32)
        return conv(lhs, rhs, *args, **kwargs)
    jax.lax.conv_general_dilated = mixed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dest',default='engines/bf16');ap.add_argument('--full',action='store_true');ap.add_argument('--standard-sort',action='store_true');ap.add_argument('--frames',type=int,default=250);ap.add_argument('--skip-encoder',action='store_true');ap.add_argument('--levels',type=int,choices=range(1,13),default=12);ap.add_argument('--transpose',action='store_true');ap.add_argument('--half-conv', action='store_true');ap.add_argument('--half-encoder',action='store_true');a=ap.parse_args()
    if a.frames<1 or a.frames>250: ap.error('--frames must be 1 to 250')
    if a.skip_encoder and a.half_encoder: ap.error('cannot skip a half encoder')
    original_conv=jax.lax.conv_general_dilated
    if a.half_conv or a.half_encoder: half_convolutions()
    path=ROOT/a.dest
    path.mkdir(exist_ok=True,parents=True)
    if (path/'settings.json').exists(): raise FileExistsError('choose a fresh export directory')
    (path/'settings.json').write_text(json.dumps(vars(a),indent=2))
    frames=chunks(ROOT/'tests/fixtures/input_10s.wav')[:a.frames+1]
    if a.skip_encoder:
        ep,es,enc=encoder();enc=jax.jit(enc)
    else:
        ep,es,enc=export(path/'encode',encoder(),frames[0])
    if not a.half_conv: jax.lax.conv_general_dilated=original_conv
    mp,ms,step=export(path/'generate',sampler(not a.full,not a.standard_sort,a.levels,a.transpose),np.zeros(24,np.int32))
    gold=ROOT/'tests/fixtures/golden'; style=np.load(gold/'style_tokens.npy')
    # Use the official conditioning function to generate the runtime template.
    m=system.MagentaRTSystem.__new__(system.MagentaRTSystem);m._model=model.get_model_class('mrt3_base')();m.cfg_scales=CFG;m.top_k=30;m.temperature=1.0
    blank=np.zeros(8,np.int32); x=np.array(block(m,style,blank,ROLE_NAMES[0])[0].values).reshape(24).copy()
    print('condition template:',x)
    np.savetxt(path/'condition.txt',x,fmt='%d')
    times=[]; result=[]; inputs=[]; outputs=[]
    for i,frame in enumerate(frames):
        start=time.perf_counter(); c,es=enc(ep,es,frame); c=np.asarray(c)
        if not i:continue
        split=time.perf_counter(); inputs.append(c); x[12:20]=c+7
        z,ms=step(mp,ms,x);z=np.asarray(z);end=time.perf_counter()
        outputs.append(z[3840:]);result.append(z[:3840].reshape(1920,2))
        times.append([1000*(split-start),1000*(end-split),1000*(end-start)])
    samples=np.concatenate(result);sf.write(path/'test.wav',samples,48000,subtype='PCM_16')
    np.savetxt(path/'times.csv',times,delimiter=',',header='encoder_ms,sampler_ms,total_ms')
    for name,arr in [('input_tokens',inputs),('output_tokens',outputs)]:
        np.save(path/(name+'.npy'),arr);ref=np.load(gold/(name+'.npy'))[:len(arr)]
        print(name,'match',np.mean(ref==arr),'first different rows',np.flatnonzero(np.any(ref!=arr,axis=1))[:4])
    print('warm encoder, sampler, total (p50/95/99 ms)',np.percentile(times[5:],[50,95,99],axis=0),'peak',np.max(abs(samples.astype(int))))
if __name__=='__main__':main()
