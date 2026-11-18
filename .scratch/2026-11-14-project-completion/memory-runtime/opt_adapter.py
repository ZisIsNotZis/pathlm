"""仅排除未使用的Llama依赖；原作者OPT/mixin实现AST完整不改。"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
ASSET=ROOT/'.tmp/rmt-2.7b-8k/1b36f19029009cf14ad4f3b60fc4790dc857d486'

def load_opt():
    manifest=json.loads((OUT/'author-source-manifest.json').read_text(encoding='utf-8'))
    source=Path(manifest['directory'])/'auto_compressor.py'
    raw=source.read_bytes()
    expected=next(f['sha256'] for f in manifest['files'] if f['file']=='auto_compressor.py')
    assert hashlib.sha256(raw).hexdigest()==expected
    tree=ast.parse(raw,filename=str(source))
    removed=[];body=[]
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=='modeling_flash_llama':
            assert [a.name for a in node.names]==['LlamaForCausalLM']
            removed.append({'kind':'import','line':node.lineno})
        elif isinstance(node,ast.ClassDef) and node.name=='LlamaAutoCompressorModel':
            removed.append({'kind':'class','name':node.name,'line':node.lineno})
        else:body.append(node)
    assert len(removed)==2,removed
    filtered=ast.Module(body=body,type_ignores=tree.type_ignores)
    module=types.ModuleType('reviewed_author_opt')
    module.__file__=str(source)
    sys.modules[module.__name__]=module
    exec(compile(filtered,str(source),'exec'),module.__dict__)
    equivalence={node.name:hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest() for node in body if isinstance(node,(ast.ClassDef,ast.FunctionDef))}
    proof={'original_sha256':expected,'excluded':removed,'retained_definition_ast_sha256':equivalence,'retained_nodes_identical':all(a is b for a,b in zip(body,[n for n in tree.body if n not in [v for v in tree.body if (isinstance(v,ast.ImportFrom) and v.module=='modeling_flash_llama') or (isinstance(v,ast.ClassDef) and v.name=='LlamaAutoCompressorModel')]]))}
    return module,proof

def independent_state(output):
    """唯一跨调用tensor；不保留output/KV/hidden或view。"""
    state=output.softprompt.detach().clone().contiguous()
    assert state._base is None and state.grad_fn is None
    assert state.untyped_storage().nbytes()==state.numel()*state.element_size()
    return state
