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

def section(path, start, end):
    s = path.read_text(encoding="utf-8")
    if s.count(start) != 1:
        raise RuntimeError(f"Unexpected {start!r} in {path}")
    pos = s.index(start)
    return s[pos:s.index(end, pos + len(start))]

# Desktop 0.2.46 has its own Control and host. Bring over the compatible
# optimizations without replacing newer model support or the UI bundle.
repo = here.parents[1]
control = stage/'host/server/control-runtime.mjs'
patch(control, '  let passiveEngineSnapshot = null;',
      '  let inventoryRead = null;\n  let passiveEngineSnapshot = null;')
patch(control, '  const invalidateEngineStatus = () => {',
      '  const invalidateEngineStatus = () => {\n    inventoryRead = null;')
inventory = ('    async engines() {', '    /** Switch to an installed engine')
patch(control, section(control, *inventory),
      section(repo/'app/host/server/control-runtime.mjs', *inventory))

# A failed name lookup or permission error does not confirm a stopped server.
runtime = stage/'control/strata_control/runtime.py'
probe = ('    def _port_let_go(', '    def _close_owner_pipe(')
patch(runtime, section(runtime, *probe), section(repo/'terminal/strata_control/runtime.py', *probe))

# Keep 0.2.46's continuation handling, prompt lock and "closed" flag.
server = serve/'server.py'
helper = section(repo/'terminal/serve/server.py', '    def _encode_rendered(', '    @contextlib.contextmanager')
start = '        closed = prompt.rstrip().endswith(self.think_end)\n'
patch(server, section(server, start, '    @staticmethod\n    def _fetch_images('),
      start + '        return self._encode_rendered(prompt, changed, store), closed\n\n' + helper)
patch(server, '        def lcp(a, b):\n            n = 0',
      '        def lcp(a, b):\n            if len(a) <= len(b) and a == b[:len(a)]:\n                return len(a)\n            n = 0')
patch(server, '''            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        def safe_head_ids(msgs):''', '''            with self._encode_lock:
                return self._encode_rendered(text, changed, store=False)

        def safe_head_ids(msgs):''')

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
