"""CPU-only reanalysis: explicit correlation/EID binding, then CPU annotation ancestry.

Never infer a provider from a GPU function name alone. Runtime timestamps are not
used as CPU nesting boundaries; the retained traces show these clocks disagree.
"""
import collections, hashlib, json, sys
from pathlib import Path

def analyze(events, observer=None):
    threads=collections.defaultdict(list); runtimes=collections.defaultdict(set); runtime_events=collections.defaultdict(list); kernels=[]
    for i,e in enumerate(events):
        if e.get('ph')!='X' or 'dur' not in e: continue
        cat=e.get('cat'); a=e.get('args',{})
        if cat in ('cpu_op','user_annotation'):
            threads[e['pid'],e['tid']].append((i,e))
        elif cat in ('cuda_runtime','cuda_driver','hip_runtime') and a.get('correlation') is not None:
            runtimes[a['correlation']].add((e['pid'],e['tid'],a.get('External id')))
            runtime_events[a['correlation']].append(e)
        elif cat=='kernel': kernels.append(e)
    contexts=collections.defaultdict(list); bounds=collections.defaultdict(list); descendants=collections.defaultdict(set); cpu_contexts={}
    parents=collections.Counter(); cpu_names=set(); obs=(observer or {}).get('kernels',{})
    for thread,rows in threads.items():
        stack=[]
        for i,e in sorted(rows,key=lambda x:(x[1]['ts'],-x[1]['dur'],x[0])):
            end=e['ts']+e['dur']
            while stack and end>stack[-1][0]+.01: stack.pop()
            aten,op,lib=stack[-1][1] if stack else (None,None,None)
            name=e['name']; eid=e.get('args',{}).get('External id'); key=(*thread,eid)
            if name.startswith('aten::'):
                cpu_names.add(name); current=name.split('.')[0]
                parents[current,aten]+=1; aten=current
            if name.startswith('gc_cov/op/'): op=name.removeprefix('gc_cov/op/')
            if name.startswith('gc_cov/kernel/'):
                lib=name.removeprefix('gc_cov/kernel/')
                for _,_,ancestor in stack:
                    if ancestor[-1] is not None: descendants[ancestor].add((op,lib))
                if eid is not None: descendants[key].add((op,lib))
            ctx=(aten,op,lib)
            cpu_contexts[i]=ctx
            if eid is not None:
                contexts[key].append(ctx);bounds[key].append((e['ts'],end))
            stack.append((end,ctx,key))
    grouped={}; unknown=[]; ambiguous=[]; binding=collections.Counter()
    for e in kernels:
        a=e.get('args',{}); links=runtimes.get(a.get('correlation'),set())
        owner=lib=None; reason=None
        if len(links)!=1: reason='runtime_correlation_not_unique'
        else:
            link=next(iter(links)); kernel_eid=a.get('External id')
            # A field absent on exactly one side is not a contradictory ID.
            # Accept only when the present ID resolves uniquely on the runtime
            # thread AND the runtime lies wholly inside that same CPU event.
            if (link[-1] is None)!=(kernel_eid is None):
                candidate=(*link[:2],link[-1] if link[-1] is not None else kernel_eid)
                rs=runtime_events[a.get('correlation')];bs=bounds.get(candidate,[])
                if len(rs)==len(bs)==1 and bs[0][0]<=rs[0]['ts'] and bs[0][1]>=rs[0]['ts']+rs[0]['dur']:
                    link=candidate;kernel_eid=candidate[-1];binding['one_id_absent_agreed_cpu_containment']+=1
            ctxs=contexts.get(link,[])
            if link[-1] is None and kernel_eid is None:
                # Some original Native records omit BOTH external IDs. Keep the
                # already-supported unique correlation plus strict CPU containment.
                rs=runtime_events[a.get('correlation')]
                if len(rs)==1:
                    rt=rs[0]
                    containers=[(x['dur'],i) for i,x in threads[rt['pid'],rt['tid']]
                        if x['ts']<=rt['ts'] and x['ts']+x['dur']>=rt['ts']+rt['dur']]
                    if containers:
                        minimum=min(v[0] for v in containers); innermost={cpu_contexts[i] for dur,i in containers if dur==minimum}
                        if len(innermost)==1:
                            aten,op,possible_lib=next(iter(innermost));owner=op or aten
                            if obs.get(possible_lib,{}).get('name')==e['name']:lib=possible_lib
                            binding['both_ids_absent_unique_runtime_cpu_containment']+=1
                if owner is None:reason='missing_ids_without_unique_cpu_containment'
            elif link[-1] is None or link[-1]!=kernel_eid: reason='external_id_mismatch'
            elif len(ctxs)!=1: reason='cpu_external_id_not_unique'
            else:
                aten,op,outerlib=ctxs[0]; owner=op or aten
                options=set(descendants.get(link,set()))
                if outerlib: options.add((op,outerlib))
                matches={(o,k) for o,k in options if obs.get(k,{}).get('name')==e['name']}
                if len(matches)==1:
                    annotated_op,lib=next(iter(matches)); owner=annotated_op or owner
                    binding['explicit_ids_and_cpu_annotated_jit']+=1
                elif len(matches)>1:
                    ambiguous.append(dict(name=e['name'],external_id=a.get('External id'),correlation=a.get('correlation'),matches=sorted(matches,key=str)))
                    reason='annotated_provider_ambiguous'; owner=None
                else: binding['explicit_ids_cpu_api_only']+=1
                if owner is None: reason=reason or 'no_cpu_api'
        key=owner or 'unattributed::'+e['name']
        row=grouped.setdefault(key,dict(operator=key,kernel_count=0,kernel_us=0.,gems_kernel_count=0,kernels={},proof_ids=[]))
        row['kernel_count']+=1;row['kernel_us']+=e['dur']
        k=row['kernels'].setdefault(e['name'],dict(count=0,us=0.));k['count']+=1;k['us']+=e['dur']
        proof=obs.get(lib)
        if owner and proof and proof['calls']>0 and proof.get('compiled_hashes') and 'None' not in proof['compiled_hashes']:
            row['gems_kernel_count']+=1
            if lib not in row['proof_ids']:row['proof_ids'].append(lib)
        if owner is None:unknown.append(dict(name=e['name'],external_id=a.get('External id'),correlation=a.get('correlation'),reason=reason))
    return dict(aten_parent_counts=[dict(operator=k[0],parent=k[1],count=v) for k,v in sorted(parents.items(),key=lambda x:str(x[0]))],
        kernel_count=len(kernels),kernel_us=sum(e['dur'] for e in kernels),operators=sorted(grouped.values(),key=lambda x:x['operator']),
        unattributed=unknown,ambiguous_providers=ambiguous,binding_counts=dict(binding),aten_cpu_names=sorted(cpu_names),
        rule='Unique kernel/runtime correlation + matching External id + same-thread CPU event; provider requires nested CPU annotation and recorded actual JIT/source/hash; all unmatched retained')

if __name__=='__main__':
    p=Path(sys.argv[1]);dest=Path(sys.argv[2]);obs=json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv)>3 else None
    raw=p.read_bytes();result=analyze(json.loads(raw)['traceEvents'],obs)
    result.update(trace_sha256=hashlib.sha256(raw).hexdigest(),trace_bytes=len(raw),analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert not dest.exists();dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(kernels=result['kernel_count'],operators=len(result['operators']),unattributed=len(result['unattributed']),ambiguous=len(result['ambiguous_providers']))))
