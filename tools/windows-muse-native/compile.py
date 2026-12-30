"""Build the fork's GGUF CUDA runner with MSVC, NVIDIA nvcc 13.x and a Windows SDK."""
import concurrent.futures, os, sys, shutil, subprocess
from pathlib import Path
src=Path(__file__).resolve().parents[2]/'engine'
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=True)
os.chdir(out)
def update(p,s):
    if not p.exists() or p.read_text(encoding="utf-8")!=s:p.write_text(s,encoding="utf-8")
g=src/'src/glimmer15'
for name in ['runner','glimmer','third_party']:
    for f in (g/name).rglob('*'):
        if not f.is_file():continue
        dst=f.relative_to(g)
        dst.parent.mkdir(parents=True,exist_ok=True)
        s=f.read_text(encoding="utf-8")
        if f.name=='linear.cu' and f.parent.name=='kernels':
            s=s.replace('bool small)', 'bool selectSmall)').replace('==small?', '==selectSmall?')
        if f.name=='gguf.cu':
            # nvcc on Windows parses a pragma after a braceless constexpr-if incorrectly.
            # In product128<10> (Q2_K) has_steps is false but minimum is true.
            # nvcc 13.1.115 drops the shared.offset store after the loop unless
            # the loop has an explicit scope. Keep the store outside that scope.
            guard = '            if constexpr(has_steps(T))\n                #pragma unroll\n'
            store = '            if constexpr(minimum)reinterpret_cast<U*>(&shared.offset[o][r][t/2])[t%2]=h.offsets(t%2);'
            if s.count(guard) != 1 or s.count(store) != 1 or s.index(guard) > s.index(store):
                raise RuntimeError("Review the Windows Q2_K workaround for this version of gguf.cu")
            s=s.replace(guard,guard.replace('has_steps(T))','has_steps(T)){'))
            s=s.replace(store,'            }\n'+store)
            s=s.replace('if constexpr(kind(T)!=floats)\n            #pragma unroll','if constexpr(kind(T)!=floats){\n            #pragma unroll')
            s=s.replace('            }\n    }\n};\ntemplate<int W> using Entry','            }\n        }\n    }\n};\ntemplate<int W> using Entry')
            s=s.replace('            }\n    }\n}\n// Four warps split K','            }\n        }\n    }\n}\n// Four warps split K')
            s=s.replace('            }\n        a+=256;', '            }\n        }\n        a+=256;')
        if f.name=='tp_collectives.cu':
            s=s[:s.index('#include <spawn.h>')]+s[s.index('namespace glimmer::comm'):]
            s=s[:s.index('    if(!valid(ids)')]+'    return false;\n}\n'+s[s.index('bool Group::init'):]
        if f.name=='gguf_tile.cpp':
            # Repack disjoint row tiles in parallel without a separate OpenMP DLL.
            s='#include <future>\n#include <thread>\n#include <algorithm>\n'+s
            s=s.replace('    #pragma omp parallel for schedule(static)\n    for(int n=0;n<rows/8;n++)', '''    const int workers=std::max(1,std::min({8,int(std::thread::hardware_concurrency()),rows/128}));
    auto part=[&](int worker){
    for(int n=worker*(rows/8)/workers;n<(worker+1)*(rows/8)/workers;n++)''')
            assert s.rstrip().endswith('    }\n}\n}')
            s=s.rstrip()[:-3]+'''    };
    std::future<void> work[8];
    for(int i=1;i<workers;i++)work[i]=std::async(std::launch::async,part,i);
    part(0);
    for(int i=1;i<workers;i++)work[i].get();
}
}
'''
        if f.name=='repack.cpp':
            s=s.replace('std::free(ptr)','_aligned_free(ptr)').replace('if(posix_memalign(&p,128,n*sizeof(T)))','if(!(p=_aligned_malloc(n*sizeof(T),128)))')
        if f.name=='loader.cpp':
            s='''#include "weights.hpp"
#include <stdexcept>
namespace glimmer {
Weights::Weights(const std::filesystem::path& dir, bool draft) {
  if (dir.extension()!=".gguf") throw std::invalid_argument("Windows sm86 build requires GGUF");
  load_gguf(dir,draft);
}
}
'''
        if f.name=='glimmer_runner.cu':
            s=s.replace('#include <cstdlib>', '''#include <cstdlib>
inline int setenv(const char* k,const char* v,int overwrite) {
    return overwrite||!std::getenv(k) ? _putenv_s(k,v) : 0;
}''')
        update(dst,s)
files=['glimmer/'+n+'.cu' for n in ('kernels/linear kernels/attn_prep kernels/attn_int8 kernels/attn_sm86 kernels/norm_quant_sm86 prefill/attention target/target_engine draft/dflash_engine draft/spec_commit selector/selector_sm86 tp/tp_collectives prefill/linear prefill/transport kernels/gguf').split()]
files+=['runner/sampling.cu','runner/glimmer_runner.cu','runner/control.cpp','runner/request.cpp',str(src/'src/quant/dequant.cpp')]+['glimmer/weights/'+n+'.cpp' for n in ['loader','repack','gguf','gguf_tile']]
def obj(n):return Path(n).parent.name+'_'+Path(n).stem+'.obj'
def run(n):
    o=obj(n)
    if Path(o).exists() and Path(o).stat().st_mtime>Path(n).stat().st_mtime:return True
    args=['-DGLIMMER_GGUF','-DNOMINMAX','-D_CRT_SECURE_NO_WARNINGS','-I.','-Ithird_party','-I'+str(src/'include')]
    if n.endswith('cu'):
        cmd=['nvcc','--use-local-env','-std=c++17','-arch=sm_86','-O3','--expt-relaxed-constexpr','-Xcompiler=/utf-8,/MT,/bigobj','-c',n,'-o',o,*args]
    else:
        cmd=['cl','/nologo','/utf-8','/EHsc','/bigobj','/std:c++20','/MT','/O2','/c',n,'/Fo'+o,*args]
    with open(o+'.log','w') as log:
        proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    print(n,proc.returncode,flush=True)
    return proc.returncode==0
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    if not all(list(pool.map(run,files))):sys.exit(1)
subprocess.run(['link','/NOLOGO','/OUT:niksan-sm86.exe','/STACK:8388608',*[obj(n) for n in files],'cudart_static.lib','advapi32.lib','user32.lib','shell32.lib','kernel32.lib','ole32.lib'],check=True)
