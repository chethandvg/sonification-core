# Sonification core: WebAssembly bindings

WebAssembly build of [sonification-core](https://github.com/chethandvg/sonification-core) for browsers and Node. Function names match the Rust crate. WebAssembly has its own maths library, so results that use exp, log, pow, sin or cos (rendered samples among them) can differ from the native build in their last bits; CI checks every result against the shared golden vectors within their tolerances (1e-12 for renders), and the SHA-256s of rendered WAV files exactly.

```bash
npm install @chethandvg/sonification-core
```

In Node the package is ready as soon as it is loaded, with `require` or with `import`:

```js
const lib = require("@chethandvg/sonification-core");
console.log(lib.version()); // "0.1.1"
```

The `/web` build is for browsers. It is an ES module that fetches its `.wasm` file from beside itself, so wait for its default export once before calling anything. The bare name below needs a bundler or an import map; a page can also import the file by its path, `pkg/web/sonification_core_wasm.js`. A bundler that builds for browsers gets this build for the package's bare name too.

```js
import init, * as lib from "@chethandvg/sonification-core/web";

await init();
console.log(lib.version()); // "0.1.1"
```

If your bundler does not copy the `.wasm` file for you, import it by its path, `@chethandvg/sonification-core/pkg/web/sonification_core_wasm_bg.wasm`, and hand its address to the default export: `await init({ module_or_path: url })`.

Both builds come with TypeScript declarations.

Mappings, events, manifests and reports are plain objects (typed arrays inside them are accepted); signals come back as `Float64Array` and WAV files as `Uint8Array`. `write_manifest(info, series, sample_rate, seed)` returns `[manifest, wav]`, and `verify_wav(manifest, wav)` checks that file against its manifest. Sample rates must be whole numbers up to 2³² − 1 and seeds whole numbers up to 2⁵³ − 1; trailing settings left `undefined` take the defaults (44 100 Hz, seed 0, and the detector's 1 ms hop, 20 ms windows, 6 dB threshold, 50 ms gap and −90 dB floor).

## Building from source

These steps are for a clone of the repository, in `bindings/wasm`; the installed package holds only the two builds.

```bash
npm install
npm run build   # pkg/web for browsers, pkg/node for Node
npm test
```

Building needs Rust with the `wasm32-unknown-unknown` target and the `wasm-bindgen` CLI at the version pinned in `Cargo.toml`.
