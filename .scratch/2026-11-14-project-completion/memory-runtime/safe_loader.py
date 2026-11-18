"""Torch显式weights_only+mmap，meta模型逐片逐tensor装BF16，全键和tie核实。"""
import gc
import json
from pathlib import Path
import time
import hashlib

from opt_adapter import ASSET,OUT,load_opt

def assemble_model(Model,config,asset,index,dtype):
    import torch
    started=time.monotonic()
    with torch.device('meta'):
        model=Model(config)
    target=model.state_dict()
    expected=set(target)
    assert set(index['weight_map'])==expected,{'missing':sorted(expected-set(index['weight_map'])),'unexpected':sorted(set(index['weight_map'])-expected)}
    seen=set();source_dtypes=set();tie_hashes={};shapes={key:tuple(value.shape) for key,value in target.items()}
    del target
    for name in sorted(set(index['weight_map'].values())):
        state=torch.load(Path(asset)/name,map_location='cpu',weights_only=True,mmap=True)
        assert isinstance(state,dict) and all(isinstance(v,torch.Tensor) for v in state.values())
        declared={key for key,shard in index['weight_map'].items() if shard==name}
        assert set(state)==declared,{'shard':name,'missing':sorted(declared-set(state)),'unexpected':sorted(set(state)-declared)}
        for key in list(state):
            tensor=state.pop(key)
            assert key not in seen and tuple(tensor.shape)==shapes[key],key
            source_dtypes.add(str(tensor.dtype))
            if key in ('model.decoder.embed_tokens.weight','lm_head.weight'):
                assert tensor.is_contiguous()
                raw=tensor.detach().view(torch.uint8).reshape(-1)
                digest=hashlib.sha256()
                for block in raw.split(4*1024*1024):digest.update(memoryview(block.numpy()))
                tie_hashes[key]=digest.hexdigest()
                del raw,block
            value=tensor.to(dtype=dtype) if tensor.is_floating_point() else tensor
            # assign=True把meta占位替换为真实tensor，不同时创建完整FP32模型。
            result=model.load_state_dict({key:value},strict=False,assign=True)
            assert not result.unexpected_keys,result
            seen.add(key)
            del tensor,value
        del state
        gc.collect()
    assert seen==expected
    source_tie_raw_equal=len(tie_hashes)==2 and len(set(tie_hashes.values()))==1
    if config.tie_word_embeddings:assert source_tie_raw_equal,'原checkpoint的tie张量原始字节不一致'
    assert all(p.device.type!='meta' for p in model.parameters())
    assert all(b.device.type!='meta' for b in model.buffers())
    input_weight=model.get_input_embeddings().weight
    output_weight=model.get_output_embeddings().weight
    tie_values_equal=torch.equal(input_weight,output_weight)
    if config.tie_word_embeddings:assert tie_values_equal,'checkpoint输入/输出词嵌入与声明tie不一致'
    model.tie_weights()
    tie_storage_equal=model.get_input_embeddings().weight.untyped_storage().data_ptr()==model.get_output_embeddings().weight.untyped_storage().data_ptr()
    if config.tie_word_embeddings:assert tie_storage_equal
    model.eval()
    return model,{'source_dtypes':sorted(source_dtypes),'runtime_dtype':str(dtype),'index_keys':len(expected),'loaded_keys':len(seen),'all_parameters_materialized':True,'all_buffers_materialized':True,'source_tie_raw_equal':source_tie_raw_equal,'source_tie_hashes':tie_hashes,'tie_values_equal_before_bind':tie_values_equal,'tie_storage_equal':tie_storage_equal,'seconds':time.monotonic()-started,'parameter_count':sum(p.numel() for p in model.parameters()),'weights_only':True,'mmap':True,'meta_init':True}

def load_rmt(dtype):
    from transformers import OPTConfig
    manifest=json.loads((OUT/'weight-manifest.json').read_text(encoding='utf-8'))
    official=json.loads((OUT/'hub-metadata.json').read_text(encoding='utf-8'))
    assert manifest['revision']==official['sha']=='1b36f19029009cf14ad4f3b60fc4790dc857d486'
    assert len(manifest['assets'])==2
    small=json.loads((OUT/'small-assets.json').read_text(encoding='utf-8'))
    assert small['revision']==official['sha']
    index_identity=json.loads((OUT/'index-asset.json').read_text(encoding='utf-8'))
    for asset in small['assets']+[index_identity]:
        actual=ASSET/asset['file']
        assert actual.stat().st_size==asset['bytes']
        assert hashlib.sha256(actual.read_bytes()).hexdigest()==asset['sha256'],asset['file']
    for verified in manifest['assets']:
        declared=next(a for a in official['siblings'] if a['rfilename']==verified['file'])
        assert verified['sha256']==declared['lfs']['sha256']
        assert (ASSET/verified['file']).stat().st_size==verified['bytes']==declared['size']
    config=OPTConfig.from_pretrained(str(ASSET),local_files_only=True)
    assert config.accumulate_summary is False and config.summary_length==50
    module,proof=load_opt()
    index=json.loads((ASSET/'pytorch_model.bin.index.json').read_text(encoding='utf-8'))
    return assemble_model(module.OPTAutoCompressorModel,config,ASSET,index,dtype)
