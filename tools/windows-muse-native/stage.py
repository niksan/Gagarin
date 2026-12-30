from pathlib import Path
import shutil, sys, json

here = Path(__file__).resolve().parent
stage, build = map(Path, sys.argv[1:3])
serve = stage/'control/serve'
assert (stage/'control/VERSION').read_text().strip()=='0.1.98'
assert json.loads((stage/'control/data/glimmer-sources.json').read_bytes())['released']
assert (stage/'host/server/glimmer.mjs').exists()

def patch(path, old, new):
    s=path.read_text(encoding="utf-8")
    if new in s: return
    if s.count(old)!=1: raise RuntimeError(f"Unexpected version of {path}")
    path.write_text(s.replace(old,new), encoding="utf-8")

shutil.copyfile(here/'niksan_sm86.py', serve/'niksan_sm86.py')
shutil.copyfile(build/'niksan-sm86.exe', serve/'niksan-sm86.exe')
plugins = stage/'host/server/agent/plugins'
shutil.copyfile(here/'muse-order.mjs', plugins/'muse-order.mjs')
patch(plugins/'strata-context.mjs', "export const name = 'strata-context';",
      "import { museOrder } from './muse-order.mjs';\nexport const name = 'strata-context';")
patch(plugins/'strata-context.mjs', '  return withMessages(options, messages);\n}\n/** The paragraph about helpers',
      '  return withMessages(options, museOrder(options, messages));\n}\n/** The paragraph about helpers')
license_files=['LICENSE','notices/TUNDRA-MIT.txt','engine/src/glimmer15/third_party/nlohmann/LICENSE.MIT']
(stage/'LICENSE.txt').write_text('\n\n'.join((here.parents[1]/f).read_text(encoding="utf-8")
                                          for f in license_files),encoding="utf-8")
shutil.copyfile(here.parents[1]/'engine/third_party/strata-ggml/LICENSE',stage/'LICENSE-ggml.txt')
patch(serve/'server.py', 'from serve import muse_kind  # noqa: E402', 'from serve import muse_kind, niksan_sm86  # noqa: E402')
patch(serve/'server.py', 'self.proc = popen("the Strata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,',
      'self.proc = niksan_sm86.start(popen, exe, args, cwd=cwd, stdin=subprocess.PIPE,')
patch(stage/'host/server/app-updater.mjs', "check: () => call('/app-update/check')",
      "check: async () => ({available:false, current:'0.2.46'})")
