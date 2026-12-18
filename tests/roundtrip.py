"""Exercise all saved streams on synthetic weights with no model during decode."""
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

exe = Path(sys.argv[1]).resolve()
rng = random.Random(42)
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    rows = 4097
    src = root/'source.safetensors'
    layout = {
        'x':dict(dtype='BF16', shape=[rows-1,128],data_offsets=[0,(rows-1)*256]),
        'y':dict(dtype='BF16', shape=[128],data_offsets=[(rows-1)*256,rows*256]),
    }
    h = json.dumps(layout).encode()
    h += b' '*(-len(h)%8)
    raw = b''.join(struct.pack('<f',rng.gauss(0,0.02))[2:] for _ in range(rows*128))
    original = struct.pack('<Q',len(h)) + h + raw
    src.write_bytes(original)

    def run(*args, fail=False):
        result = subprocess.run([exe,*args],cwd=root,capture_output=True,text=True)
        assert bool(result.returncode)==fail, (args,result.stdout,result.stderr)

    run('train','--steps','20','--ticks','4','--controls','1','--model',src,
        '--seed','73','--width','193','--height','137')
    run('pair','--dir','paired','--steps','20','--ticks','4','--controls','1',
        '--model',src,'--seed','73','--width','193','--height','137')
    run('adaptive','--dir','adaptive','--steps','20','--ticks','4','--controls','1',
        '--model',src,'--seed','73','--width','193','--height','137')
    nr=root/'neuron'
    nr.mkdir()
    (nr/'plan.bin').write_bytes(b'\0'*8)
    run('neuron','--dir',nr,'--steps','20','--controls','1','--model',src,fail=True)
    (nr/'plan.bin').write_bytes(bytes(i%7 for i in range(rows-1+128)))
    run('neuron','--dir',nr,'--steps','20','--controls','1','--model',src,
        '--seed','73','--width','193','--height','137','--quantum','0.001')
    # Layer 10 precedes 9 on disk. Only the aligned, decoded predecessor
    # explains the next layer's random signs. Vectors stay untouched.
    hr=root/'hierarchy'
    tensor_names=['model.layers.10.mlp.down_proj.weight','model.layers.9.mlp.down_proj.weight']
    split=(rows-1)*128
    schema={key:dict(dtype='BF16',shape=[2048,128],data_offsets=[j*split,(j+1)*split])
            for j,key in enumerate(tensor_names)}
    schema['y']=layout['y']
    b=json.dumps(schema).encode()
    b+=b' '*(-len(b)%8)
    prefix=struct.pack('<Q',len(b))+b
    hs=root/'hierarchy.safetensors'
    hs.write_bytes(prefix+raw)
    targets=root/'targets.safetensors'
    pattern=rng.randbytes(split//2)
    symbols=b''.join((b'\x80\xbc' if v&1 else b'\x80\x3c') for v in pattern)
    prior=b''.join((b'\x80\x42' if v&1 else b'\0\0') for v in pattern)
    exact=prefix+symbols+prior+raw[-256:]
    targets.write_bytes(exact)
    run('hierarchy','--dir',hr,'--model',hs,'--targets',src,'--steps','20',fail=True)
    run('hierarchy','--dir',hr,'--model',hs,'--targets',targets,'--steps','20',
        '--controls','1','--seed','73','--width','193','--height','137')
    # A signed permutation between the two layers. A same-row predictor
    # sees independent signs, whereas learned routing should recover all.
    rr=root/'rate'
    prior=b''.join((b'\x80\xbc' if v&1 else b'\x80\x3c') for v in pattern)
    next_rows=bytearray(prior[256:]+prior[:256])
    for j in range(1,len(next_rows),2):
        next_rows[j]^=128
    shifted=prefix+next_rows+prior+raw[-256:]
    targets.write_bytes(shifted)
    run('rate','--dir',rr,'--model',hs,'--targets',targets,'--steps','20',
        '--controls','1','--seed','73','--width','193','--height','137')
    transfer=root/'transfer'
    run('rate','--dir',transfer,'--model',hs,'--donor',src,'--targets',targets,
        '--steps','20','--seed','73','--width','193','--height','137')
    assert (transfer/'network.bin').read_bytes()!=(rr/'network.bin').read_bytes()
    shared=root/'shared'
    frozen=transfer/'network.bin'
    run('rate','--dir',shared,'--model',hs,'--network',frozen,'--donor',src,fail=True)
    run('rate','--dir',shared,'--model',hs,'--network',frozen,'--targets',targets,
        '--seed','73','--width','193','--height','137')
    assert not (shared/'network.bin').exists()
    assert (shared/'rate.nrn').read_bytes()==(transfer/'rate.nrn').read_bytes()
    hs.unlink()
    targets.unlink()
    src.unlink()
    (transfer/'xyz.fp16').unlink()
    run('recover','--dir',transfer,'--mode','rate')
    assert (transfer/'rate.safetensors').read_bytes()==shifted
    (shared/'xyz.fp16').unlink()
    run('recover','--dir',shared,'--mode','rate',fail=True)
    run('recover','--dir',shared,'--mode','rate','--network',frozen)
    assert (shared/'rate.safetensors').read_bytes()==shifted
    run('recover','--dir',shared,'--mode','bits','--network',frozen,fail=True)
    # One rank-one correction affecting only the first input of row zero.
    (shared/'rate-kl.bf16').write_bytes(raw[-256:])
    adapter=shared/'adapter.bin'
    args=['recover','--dir',shared,'--mode','rate','--network',frozen,'--adapter','1']
    run(*args,fail=True)
    args+=['--distilled','1']
    run(*args,fail=True)
    body=struct.pack('<4sIII',b'LRA1',1,0,1)
    body+=struct.pack('<H',0x3f80)+bytes(2047*2)+struct.pack('<H',0x3f80)+bytes(127*2)
    h=2166136261
    for x in body:
        h=((h^x)*16777619)&0xffffffff
    blob=struct.pack('<II',len(body),h)+body
    adapter.write_bytes(blob)
    run(*args)
    target=shared/'rate-kl-adapter.safetensors'
    first=1+struct.unpack('<f',b'\0\0'+next_rows[:2])[0]
    expected=prefix+struct.pack('<f',first)[2:]+shifted[len(prefix)+2:]
    assert target.read_bytes()==expected
    for bad in [blob[:-1],blob+b'0',blob[:-1]+b'1']:
        adapter.write_bytes(bad)
        run(*args,fail=True)
        assert target.read_bytes()==expected
    # Reconstruct signed rank-one factors from two sets of pooled spikes.
    # Only bank zero has nonzero synapses. Its sign yields +/- 1/4.
    run('recover','--dir',shared,'--mode','rate','--network',frozen,'--spike-features','1')
    positions=(shared/'channels.fp16').read_bytes()
    assert len(positions)==len(tensor_names)*(2048+128)*3*2
    assert all(abs(v)<65536 for v, in struct.iter_unpack('<e',positions))
    features=(shared/'spikes.bin').read_bytes()
    offset,n,signature=struct.unpack_from('<III',features)
    assert offset==0 and n==(2048+128)*16
    (shared/'spikes.bin').unlink()
    # Identical endpoints must remain stationary at every measured fraction.
    run('trace','--dir',shared,'--network',frozen,'--model',shared/'rate.safetensors',
        '--targets',shared/'rate.safetensors','--seed','73')
    assert (shared/'trace.fp16').read_bytes()==positions*9
    keys=struct.unpack_from(f'<{n}I',features,12)
    def spike_packet(check):
        body=struct.pack('<4sIIII',b'LRS1',1,0,1,check)
        for size in (2048,128):
            body+=b'\x80\x3f'*(size//32)+bytes(size-size//16)
        h=2166136261
        for x in body:
            h=((h^x)*16777619)&0xffffffff
        return struct.pack('<II',len(body),h)+body
    adapter.write_bytes(spike_packet(signature))
    run(*args)
    restored=target.read_bytes()
    assert restored[:len(prefix)]==prefix
    assert restored[len(prefix)+split:]==shifted[len(prefix)+split:]
    for i in (0,1,100,2911,50421,128*2048-1):
        r,c=divmod(i,128)
        sign=-1 if (keys[r*16]^keys[(2048+c)*16])&1 else 1
        value=struct.unpack('<f',b'\0\0'+next_rows[2*i:2*i+2])[0]+sign/16
        pos=len(prefix)+2*i
        assert restored[pos:pos+2]==struct.pack('<f',value)[2:]
    adapter.write_bytes(spike_packet(signature^1))
    run(*args,fail=True)
    assert target.read_bytes()==restored
    (rr/'xyz.fp16').unlink()
    assert (rr/'rate.nrn').stat().st_size < (rr/'tuned.nrn').stat().st_size
    assert (rr/'matches.csv').read_text().splitlines()[1].split(',')[3:5]==['2048','2048']
    losses=[int(x.split(',')[-2]) for x in (rr/'learning.csv').read_text().splitlines()[1:]]
    assert len(losses)==11 and min(losses)==(rr/'tuned.nrn').stat().st_size
    for mode in ('rate','tuned','bits','direct'):
        run('recover','--dir',rr,'--mode',mode,'--error-map',str(int(mode=='rate')))
        assert (rr/(mode+'.safetensors')).read_bytes()==shifted
    (rr/'rate.nrn').write_bytes((rr/'rate.nrn').read_bytes()[:-1])
    run('recover','--dir',rr,'--mode','rate',fail=True)
    (rr/'rate.nrn').write_bytes((rr/'tuned.nrn').read_bytes())
    run('recover','--dir',rr,'--mode','rate',fail=True)
    run('recover','--dir',hr,'--mode','bits','--error-map','1')
    error_map=struct.unpack('<'+str(rows)+'H',(hr/'bits.errors').read_bytes())
    assert error_map[-1]==65535 and max(error_map[:-1])<=2048
    run('render','--dir',hr,'--allocation','bits','--width','361','--height','147')
    assert (hr/'bits.png').is_file()
    (hr/'bits.errors').unlink()
    (hr/'xyz.fp16').unlink()
    assert (hr/'bits.nrn').stat().st_size < (hr/'local.nrn').stat().st_size
    for mode in ('bits','local','direct'):
        run('recover','--dir',hr,'--mode',mode)
        assert (hr/(mode+'.safetensors')).read_bytes()==exact
    archive=hr/'bits.nrn'
    saved=archive.read_bytes()
    for pos in (20,len(saved)-1):
        archive.write_bytes(saved[:pos]+bytes([saved[pos]^1])+saved[pos+1:])
        run('recover','--dir',hr,'--mode','bits',fail=True)
    for bad in (saved[:-1],saved+b'\0',(hr/'local.nrn').read_bytes()):
        archive.write_bytes(bad)
        run('recover','--dir',hr,'--mode','bits',fail=True)
    archive.write_bytes(saved)
    path = root/'out'/'learned'
    assert (path/'xyz.fp16').stat().st_size == 6*rows
    for mode in ['exact','control-exact','protected','control','refined','ordered','rank','xyz']:
        run('recover','--mode',mode)
        data=(path/f'{mode}.safetensors').read_bytes()
        assert data[:-len(raw)]==original[:-len(raw)] and len(data)==len(original)
        assert (data==original)==mode.endswith('exact')
        if mode in ['protected','control']:
            assert data[-256:]==original[-256:]
    (path/'exact.rice').write_bytes(b'\0'*8)
    run('recover','--mode','exact',fail=True)
    assert (path/'exact.safetensors').read_bytes()==original
    (path/'order.u7').write_bytes(b'\0'*(112*rows))
    run('recover','--mode','ordered',fail=True)
    run('recover','--mode','xyz')
    (path/'xyz.fp16').unlink()
    run('recover','--mode','xyz',fail=True)

    duo = root/'paired'
    assert not (duo/'order.u7').exists()
    assert (duo/'xyz.fp16').stat().st_size == (duo/'order'/'xyz.fp16').stat().st_size == rows*6
    (duo/'order'/'layout.bin').unlink()
    run('render','--dir',duo,'--compare','1','--color','tensor','--width','393','--height','151')
    assert struct.unpack('>II',(duo/'comparison.png').read_bytes()[16:24]) == (393,151)

    def decode(mode, *args, fail=False):
        run('recover','--dir',duo,'--mode',mode,*args,fail=fail)
        if fail:
            return
        result = (duo/(mode+('-kl' if args else '')+'.safetensors')).read_bytes()
        assert len(result)==len(original) and result[:-len(raw)]==original[:-len(raw)]
        assert result[-256:]==(b'\0'*256 if args else original[-256:])
        return result[-len(raw):]

    def mse(data):
        def unpack(x):
            return (struct.unpack('<f',b'\0\0'+v)[0] for v, in struct.iter_unpack('<2s',x))
        return sum((x-y)**2 for x,y in zip(unpack(data),unpack(raw)))/(rows*128)

    uncorrected=mse(decode('dual'))
    for kind in ['pair','flat']:
        error=uncorrected
        assert (duo/f'{kind}.scale').stat().st_size==rows*6
        for bits in range(4,9):
            mode=f'{kind}{bits}'
            size=rows*(16*bits+(12 if kind=='flat' else 0))
            assert (duo/f'{mode}.codes').stat().st_size==size
            new=mse(decode(mode))
            assert 0<new<error, (mode,error,new)
            error=new
    decode('pair7','--distilled','1',fail=True)
    (duo/'pair7-kl.bf16').write_bytes(b'\0'*256)
    assert decode('pair7','--distilled','1')[:-256]==decode('pair7')[:-256]
    saved=(duo/'pair7.safetensors').read_bytes()
    with (duo/'pair7.codes').open('r+b') as f:
        f.write(b'\0'*112)
    decode('pair7',fail=True)
    assert (duo/'pair7.safetensors').read_bytes()==saved
    (duo/'order'/'xyz.fp16').unlink()
    decode('pair6',fail=True)
    decode('flat6')

    # No unquantized weights, training-only channel plan, cloud or direct
    # symbols may be available while recovering through the spiking path.
    run('render','--dir',nr,'--allocation','pulse','--width','361','--height','147')
    assert (nr/'pulse.png').is_file()
    (nr/'pulse.hits').unlink()
    (nr/'plan.bin').unlink()
    (nr/'xyz.fp16').unlink()
    direct=nr/'direct.nrn'
    backup=direct.read_bytes()
    direct.unlink()
    run('recover','--dir',nr,'--mode','neuron')
    checkpoint=nr/'neuron.safetensors'
    restored=checkpoint.read_bytes()
    assert restored[:-len(raw)]==original[:-len(raw)] and restored[-256:]==original[-256:]
    assert 0<mse(restored[-len(raw):])<1.e-6
    # Reference the same per-channel rounding on selected original lanes.
    for i in (0,1,127,128,192,4096,65432,352841):
        col=i%128
        tag=((i//128)%7)+((rows-1+col)%7)
        step=.001*2**(-tag/4)
        source=struct.unpack('<f',b'\0\0'+raw[i*2:i*2+2])[0]
        result=struct.unpack('<f',b'\0\0'+restored[-len(raw)+i*2:-len(raw)+i*2+2])[0]
        assert abs(result-round(source/step)*step)<max(1e-10,abs(result)*.004)
    archive=nr/'neuron.nrn'
    payload=archive.read_bytes()
    for damaged in (payload[:-1],payload+b'0',payload[:-1]+bytes([payload[-1]^1])):
        archive.write_bytes(damaged)
        run('recover','--dir',nr,'--mode','neuron',fail=True)
        assert checkpoint.read_bytes()==restored
    archive.write_bytes(payload)
    for mode in ('pulse','static'):
        run('recover','--dir',nr,'--mode',mode)
        assert (nr/(mode+'.safetensors')).read_bytes()==restored
    tag=nr/'pulse.nrn'
    original_pulse=tag.read_bytes()
    tag.write_bytes((nr/'static.nrn').read_bytes())
    run('recover','--dir',nr,'--mode','pulse',fail=True)
    tag.write_bytes(original_pulse[:-1])
    run('recover','--dir',nr,'--mode','pulse',fail=True)
    tag.write_bytes(original_pulse)
    (nr/'pulse-kl.bf16').write_bytes(b'\0'*256)
    run('recover','--dir',nr,'--mode','pulse','--distilled','1')
    assert (nr/'pulse-kl.safetensors').read_bytes()==restored[:-256]+b'\0'*256
    (nr/'network.bin').unlink()
    run('recover','--dir',nr,'--mode','neuron',fail=True)
    direct.write_bytes(backup)
    run('recover','--dir',nr,'--mode','direct')
    assert (nr/'direct.safetensors').read_bytes()==restored

    duo=root/'adaptive'
    run('render','--dir',duo,'--allocation','spatial8','--width','393','--height','151')
    assert (duo/'spatial8.png').is_file()
    assert not list(duo.glob('*.codes')) and not (duo/'order.u7').exists()
    (duo/'xyz.fp16').unlink()
    for kind in ('spatial','scalar'):
        errors=[mse(decode(kind+str(i))) for i in range(7,10)]
        assert all(0 <= x < uncorrected for x in errors)
        assert errors[-1] < errors[0], errors
    blob=duo/'spatial8.asd'
    packed=blob.read_bytes()
    assert 1 < struct.unpack_from('<I',packed,8)[0] <= 255
    saved=(duo/'spatial8.safetensors').read_bytes()
    for idx in [20,len(packed)-1]:
        bad=bytearray(packed)
        bad[idx]^=1
        blob.write_bytes(bad)
        decode('spatial8',fail=True)
        assert (duo/'spatial8.safetensors').read_bytes()==saved
    blob.write_bytes(packed[:-1])
    decode('spatial8',fail=True)
    blob.write_bytes(packed)
    n, chunks, checksum = struct.unpack_from('<III',packed,8)
    at=20+chunks
    head=bytearray(struct.pack('<III',0x31444853,n,checksum))
    for _ in range(n):
        grid, _, count, size = struct.unpack_from('<IIII',packed,at+18)
        head.extend(struct.pack('<Iff',grid,1.,0.))
        at+=34+4*count+size
    assert at==len(packed)
    headfile=duo/'spatial8.head'
    headfile.write_bytes(head)
    run('recover','--dir',duo,'--mode','spatial8','--head','1','--export-cells','1')
    assert (duo/'spatial8-head.safetensors').read_bytes()==saved
    ids=(duo/'spatial8.ids').read_bytes()
    assert len(ids)==rows*128 and max(ids[:-128])<n and ids[-128:]==bytes([255])*128
    for k in range(n):
        struct.pack_into('<f',head,16+12*k,0.97)
    headfile.write_bytes(head)
    run('recover','--dir',duo,'--mode','spatial8','--head','1')
    assert (duo/'spatial8-head.safetensors').read_bytes()!=saved
    headfile.write_bytes(head[:-1])
    run('recover','--dir',duo,'--mode','spatial8','--head','1',fail=True)
    (duo/'network.bin').unlink()
    decode('spatial8',fail=True)
    decode('scalar8')

    # A parent archive combines mixed-width embedding rows, a signed
    # Hadamard-transformed projection and an untouched BF16 vector.
    parent=root/'parent'
    parent.mkdir()
    schema={
        'model.embed_tokens.weight':dict(dtype='BF16',shape=[5,128],data_offsets=[0,1280]),
        'mlp.weight':dict(dtype='BF16',shape=[128,128],data_offsets=[1280,34048]),
        'norm.weight':dict(dtype='BF16',shape=[128],data_offsets=[34048,34304]),
    }
    header=json.dumps(schema).encode()
    layout=struct.pack('<Q',len(header))+header
    (parent/'layout.bin').write_bytes(layout)
    (parent/'vectors.bf16').write_bytes(b'\x80\x3f'*128)
    embed=bytearray(struct.pack('<4sI',b'EMB1',0)+bytes([1,2,3,4,16]))
    embed+=struct.pack('<e',1.)*5
    for bits in (1,2,3,4):
        for x in range(1-(1<<bits),1<<bits,2):
            embed+=struct.pack('<e',x)
    embed+=bytes(16+32+48+64)+b'\x00\x40'*128
    (parent/'embedding.bin').write_bytes(embed)
    projection=struct.pack('<4sII',b'PVQ1',1,1)+struct.pack('<e',1.)+bytes(30)
    projection+=struct.pack('<II',640,1)+struct.pack('<e',.5)*128+struct.pack('<ee',1.,-1.)*64
    projection+=b'\xfe\xff'*128
    (parent/'projections.bin').write_bytes(projection)
    args=['recover','--mode','parent','--dir',parent]
    run(*args)
    emb=b''.join(struct.pack('<f',v)[2:]*128 for v in [-1.,-3.,-7.,-15.,2.])
    expected=layout+emb+b'\x00\x3f\x00\xbf'*(128*64)+b'\x80\x3f'*128
    result=parent/'parent.safetensors'
    assert result.read_bytes()==expected
    for member,raw in [('embedding.bin',embed),('projections.bin',projection)]:
        for broken in [raw[:-1],raw+b'!',bytes(4)+raw[4:]]:
            (parent/member).write_bytes(broken)
            run(*args,fail=True)
            assert result.read_bytes()==expected
        (parent/member).write_bytes(raw)

    # Real CUDA projection and atlas resolution, including the optional
    # fourth pass, with independent input, output and layer selections.
    frame=root/'channels.bin'
    records=[(.002*i, .0005*i, 0., i//2, 2, i%2, .02, .06, .0001, .0002, 33., .03)
             for i in range(4)]
    def encode(width):
        return struct.pack('<4sIIII',b'SRD1',len(records),width,32,1)+b''.join(
            struct.pack(f'<{width}f',*r[:width]) for r in records)
    args=['render','--dir',root,'--width','961','--height','600']
    context = root/'context.bin'
    run(*args,'--debug','context',fail=True)
    trace = struct.pack('<4sIII',b'SRC1',896,32,128)+bytes(128*12)
    trace += struct.pack('<5e',0.,0.,0.,.5,0.)*(896*128)
    context.write_bytes(trace)
    run(*args,'--debug','context','--time','1')
    run(*args,'--debug','context','--atlas','1',fail=True)
    for bad in (trace[:-1],trace[:16]+b'X'+trace[17:],trace[:-2]+struct.pack('<e',float('nan'))):
        context.write_bytes(bad)
        run(*args,'--debug','context',fail=True)
    frame.write_bytes(encode(11))
    run(*args,'--debug','movement')
    run(*args,'--debug','impact','--atlas','1','--projection','value','--axis','column','--block','1')
    run(*args,'--debug','step',fail=True)
    run(*args,'--debug','movement','--projection','down',fail=True)
    run(*args,'--debug','impact','--block','24',fail=True)
    run(*args,'--debug','impact','--allocation','bits',fail=True)
    run(*args,'--atlas','1',fail=True)
    valid=encode(12)
    frame.write_bytes(valid)
    run(*args,'--debug','conflict','--atlas','1')
    run(*args,'--debug','step')
    run(*args,'--debug','flow',fail=True)
    checksum=2166136261
    for x in valid[20:]:
        checksum=((checksum^x)*16777619)&0xffffffff
    motion=struct.pack('<4sIII',b'SRF1',4,32,checksum)+bytes(9*12)
    motion+=b''.join(struct.pack('<5e',.001*i,0.,0.,.3,.8) for i in range(9) for _ in records)
    (root/'flow.bin').write_bytes(motion)
    run(*args,'--debug','flow','--frames','3')
    assert (root/'flow_0000.png').read_bytes()!=(root/'flow_0002.png').read_bytes()
    (root/'flow.bin').write_bytes(motion[:-1])
    run(*args,'--debug','movement')
    run(*args,'--debug','flow',fail=True)
    (root/'flow.bin').write_bytes(motion[:12]+bytes(4)+motion[16:])
    run(*args,'--debug','flow',fail=True)
    (root/'flow.bin').unlink()
    run(*args,'--debug','history',fail=True)
    field=struct.pack('<4sIII',b'SRH1',4,32,checksum)+struct.pack('<8e',.001,0.,0.,.8,.4,.6,.5,.7)*4
    (root/'history.bin').write_bytes(field)
    run(*args,'--debug','history')
    run(*args,'--debug','split','--atlas','1')
    run(*args,'--debug','transfer')
    for broken in (field[:12]+bytes(4)+field[16:],field[:-2],field[:-2]+struct.pack('<e',1.25)):
        (root/'history.bin').write_bytes(broken)
        run(*args,'--debug','history',fail=True)
    (root/'history.bin').unlink()
    pngs={(root/(s+'.png')).read_bytes() for s in ('impact-atlas','movement','conflict-atlas','step','history','split-atlas','transfer')}
    assert len(pngs)==7 and all(b.startswith(b'\x89PNG') and struct.unpack_from('>II',b,16)==(961,600) for b in pngs)
    for bad in (b'X'+valid[1:], valid[:-4], valid+b'x', valid[:8]+struct.pack('<I',13)+valid[12:],
                valid[:20]+struct.pack('<f',float('nan'))+valid[24:],
                valid[:32]+struct.pack('<f',24)+valid[36:]):
        frame.write_bytes(bad)
        run(*args,'--debug','movement',fail=True)
