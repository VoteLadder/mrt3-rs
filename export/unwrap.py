"""JAX 0.11.1 prefixes the PJRT program with a delimited IFRT metadata proto."""
from pathlib import Path
import sys
from google.protobuf.internal.decoder import _DecodeVarint

def pjrt(blob):
    size,i=_DecodeVarint(blob,0)
    if b'pjrt_ifrt' not in blob[i:i+min(size,96)] or size+i>=len(blob):
        raise ValueError('Expected JAX 0.11.1 PJRT metadata')
    return blob[i+size:]

if __name__=='__main__':
    for p in sys.argv[1:]:
        f=Path(p); b=pjrt((f/'program.bin').read_bytes());print(f,len(b),b[:48]);(f/'pjrt.bin').write_bytes(b)
