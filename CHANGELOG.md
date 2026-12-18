# Changelog

## [0.3.0](https://github.com/Quantinuum/guppyalgos/compare/v0.2.0...v0.3.0) (2026-12-18)


### ⚠ BREAKING CHANGES

* migrate Pauli exponentials and Trotter simulations to modifiers ([#177](https://github.com/Quantinuum/guppyalgos/issues/177)) (#217)
* support Guppy modifiers for comparator-based RZ ([#265](https://github.com/Quantinuum/guppyalgos/issues/265)) (#266)
* modify Ladder protocol and implementors ([#238](https://github.com/Quantinuum/guppyalgos/issues/238))
* migrate ccx_rel_phase to unitary modifiers ([#216](https://github.com/Quantinuum/guppyalgos/issues/216))
* migrate rotation helpers to unitary modifiers ([#133](https://github.com/Quantinuum/guppyalgos/issues/133))
* migrate qft to public modifier API ([#205](https://github.com/Quantinuum/guppyalgos/issues/205))
* Modify phase gate, merging it with cphase ([#167](https://github.com/Quantinuum/guppyalgos/issues/167))
* migrate phase primitives to unitary modifiers ([#119](https://github.com/Quantinuum/guppyalgos/issues/119))
* migrate half-adder inverse calls to dagger ([#121](https://github.com/Quantinuum/guppyalgos/issues/121))
* use guppylang built-in tan for ComparatorBasedRz ([#159](https://github.com/Quantinuum/guppyalgos/issues/159))
* Add unitary modifiers to transversal ([#137](https://github.com/Quantinuum/guppyalgos/issues/137))
* reflection type level arithmetic ([#152](https://github.com/Quantinuum/guppyalgos/issues/152))

### Features

* add conjugation boxes with custom unitary modifiers ([#201](https://github.com/Quantinuum/guppyalgos/issues/201)) ([2273019](https://github.com/Quantinuum/guppyalgos/commit/2273019996a3e16cf9c4edec2e3413f6c55300d6))
* add explicit qubitized power oracle modifiers ([#204](https://github.com/Quantinuum/guppyalgos/issues/204)) ([af0c210](https://github.com/Quantinuum/guppyalgos/commit/af0c2100f86569dad3fdc1438e61eef98d475d65))
* add modifiers to basic fanout and parity ([#132](https://github.com/Quantinuum/guppyalgos/issues/132)) ([6f27fb0](https://github.com/Quantinuum/guppyalgos/commit/6f27fb04fc0f196a0d5bc964de83a4e0cab25af1))
* add parameterized multi-controlled function composition ([#110](https://github.com/Quantinuum/guppyalgos/issues/110)) ([ad11380](https://github.com/Quantinuum/guppyalgos/commit/ad11380c865e8fa86cf4f53f664497d6d2cf32e9))
* add unitary modifiers to bitstring operations ([#131](https://github.com/Quantinuum/guppyalgos/issues/131)) ([bef3dee](https://github.com/Quantinuum/guppyalgos/commit/bef3deef3af2d77b0ce595402c5e829923dba584))
* Add unitary modifiers to transversal ([#137](https://github.com/Quantinuum/guppyalgos/issues/137)) ([f941ec1](https://github.com/Quantinuum/guppyalgos/commit/f941ec1f2b74352f8441a44b70b85b34c29281b4))
* Add unitary swap gate ([#138](https://github.com/Quantinuum/guppyalgos/issues/138)) ([311f0d4](https://github.com/Quantinuum/guppyalgos/commit/311f0d4e2240fd8c90329733423e29234ce51e6d))
* check signs and X-basis measurements in the symbolic verifier ([#235](https://github.com/Quantinuum/guppyalgos/issues/235)) ([f3dd6ba](https://github.com/Quantinuum/guppyalgos/commit/f3dd6ba8a2619156e65fbe2b2d693ee84ccf740b))
* expose the symbolic verifier as guppyalgos.testing.symbolic ([#234](https://github.com/Quantinuum/guppyalgos/issues/234)) ([d35ac1f](https://github.com/Quantinuum/guppyalgos/commit/d35ac1fe1530fcb1fba684a615ff2010e51c7788))
* expose unitary modifiers for controlled rotations ([#120](https://github.com/Quantinuum/guppyalgos/issues/120)) ([a556416](https://github.com/Quantinuum/guppyalgos/commit/a556416f7bdf89e119c6209751df58be6cd3c22d))
* generate modifiers for preparation circuits ([#134](https://github.com/Quantinuum/guppyalgos/issues/134)) ([8bac733](https://github.com/Quantinuum/guppyalgos/commit/8bac733142314f50f9a5cc5e436d792179fd8630))
* migrate ccx, ccy, ccz to unitary modifiers and fix the ccy sign ([#219](https://github.com/Quantinuum/guppyalgos/issues/219)) ([9f5e703](https://github.com/Quantinuum/guppyalgos/commit/9f5e70324b7c26c1123d265a57e135312f3e15ea))
* migrate half-adder inverse calls to dagger ([#121](https://github.com/Quantinuum/guppyalgos/issues/121)) ([158a5e5](https://github.com/Quantinuum/guppyalgos/commit/158a5e50a00f66584884347c72f7e1e2aabca8b4))
* migrate Pauli exponentials and Trotter simulations to modifiers ([#177](https://github.com/Quantinuum/guppyalgos/issues/177)) ([#217](https://github.com/Quantinuum/guppyalgos/issues/217)) ([3015a3b](https://github.com/Quantinuum/guppyalgos/commit/3015a3b6c4e0429afb597f3381b1e4ebf08d6703))
* migrate phase primitives to unitary modifiers ([#119](https://github.com/Quantinuum/guppyalgos/issues/119)) ([1ddc121](https://github.com/Quantinuum/guppyalgos/commit/1ddc12130b16a78294d3894eb4b27ce40de1bada))
* migrate qft to public modifier API ([#205](https://github.com/Quantinuum/guppyalgos/issues/205)) ([5a8e506](https://github.com/Quantinuum/guppyalgos/commit/5a8e506c99ef2cc45a82d25a859ea0480d5e95a0))
* migrate rotation helpers to unitary modifiers ([#133](https://github.com/Quantinuum/guppyalgos/issues/133)) ([36ea102](https://github.com/Quantinuum/guppyalgos/commit/36ea102fe108579fc4f363bcc9429b3b70437003))
* migrate small CNX helpers to unitary modifiers ([#130](https://github.com/Quantinuum/guppyalgos/issues/130)) ([7399b08](https://github.com/Quantinuum/guppyalgos/commit/7399b080f60f5414dbcd2f9912d284d75ed03f32))
* modify cnxs ([#199](https://github.com/Quantinuum/guppyalgos/issues/199)) ([0b574c5](https://github.com/Quantinuum/guppyalgos/commit/0b574c5dac9c23e8e38c6c927778d1ba45bb0cb0))
* modify fanout_log ([#221](https://github.com/Quantinuum/guppyalgos/issues/221)) ([c8d14d0](https://github.com/Quantinuum/guppyalgos/commit/c8d14d0f190d6d32d4eaf2ac223d5fad895fe1ee))
* Modify phase gate, merging it with cphase ([#167](https://github.com/Quantinuum/guppyalgos/issues/167)) ([793f5ed](https://github.com/Quantinuum/guppyalgos/commit/793f5edf229038da933641fb0ff00e658c34b220))
* new ruff rules ([#225](https://github.com/Quantinuum/guppyalgos/issues/225)) ([866c068](https://github.com/Quantinuum/guppyalgos/commit/866c0683f7c03dbb7572c9e11c84c83f5a2cdc19))
* override toffoli implementation in CnX ([#263](https://github.com/Quantinuum/guppyalgos/issues/263)) ([0f5e8d8](https://github.com/Quantinuum/guppyalgos/commit/0f5e8d8606a9d0d4826a8ccd8bf2ede0f92c0f49))
* partial toffoli ladder cnx ([#158](https://github.com/Quantinuum/guppyalgos/issues/158)) ([ac3852d](https://github.com/Quantinuum/guppyalgos/commit/ac3852d7a960ab69c71cf76766e7a165b1e21f8e))
* support Guppy modifiers for comparator-based RZ ([#265](https://github.com/Quantinuum/guppyalgos/issues/265)) ([#266](https://github.com/Quantinuum/guppyalgos/issues/266)) ([dd6bb5c](https://github.com/Quantinuum/guppyalgos/commit/dd6bb5c11216bfebc0ddd463975fda715272995f))
* support shared controls and dagger on linear SwapUp ([#232](https://github.com/Quantinuum/guppyalgos/issues/232)) ([a281c9e](https://github.com/Quantinuum/guppyalgos/commit/a281c9ef4c6048fc14a24101e602b2a2074a42a3))
* unitary dicke prep ([#242](https://github.com/Quantinuum/guppyalgos/issues/242)) ([7dbaad1](https://github.com/Quantinuum/guppyalgos/commit/7dbaad19912665befe4096a6d7bf5149a7f85157))
* unitary incrementers ([#209](https://github.com/Quantinuum/guppyalgos/issues/209)) ([3e65088](https://github.com/Quantinuum/guppyalgos/commit/3e650884c056b60025db6edb6dfb903f2906c224))
* unitary indexed and ([#206](https://github.com/Quantinuum/guppyalgos/issues/206)) ([7fd16ee](https://github.com/Quantinuum/guppyalgos/commit/7fd16eeeac9ba2a10a69a77b3c74c67ef177c28c))


### Bug Fixes

* **docs:** fixes to LaTeX syntax in docstrings ([#214](https://github.com/Quantinuum/guppyalgos/issues/214)) ([d2b8d05](https://github.com/Quantinuum/guppyalgos/commit/d2b8d0522329c4a30cfcde6a8bc233bd7403bf5c))
* **docs:** remove large output from notebook ([#226](https://github.com/Quantinuum/guppyalgos/issues/226)) ([df133ca](https://github.com/Quantinuum/guppyalgos/commit/df133ca86ff750ad9a4604f8cc1c4ba858c32fcf))
* remove the relative phase of the controlled Cuccaro carry-out dagger at n=1 ([#97](https://github.com/Quantinuum/guppyalgos/issues/97)) ([ef34480](https://github.com/Quantinuum/guppyalgos/commit/ef344803f0772e7c4ecbb76ce905ed9136f460b7))
* support descending Toffoli ladders on 1 qubit ([#123](https://github.com/Quantinuum/guppyalgos/issues/123)) ([3798877](https://github.com/Quantinuum/guppyalgos/commit/3798877a8474047216a913852d5af7cbd3a9c04a))


### Code Refactoring

* migrate ccx_rel_phase to unitary modifiers ([#216](https://github.com/Quantinuum/guppyalgos/issues/216)) ([fdf9611](https://github.com/Quantinuum/guppyalgos/commit/fdf9611456605bc6f12bda7faa8e5e24d96b00c8))
* modify Ladder protocol and implementors ([#238](https://github.com/Quantinuum/guppyalgos/issues/238)) ([0abdedb](https://github.com/Quantinuum/guppyalgos/commit/0abdedb092218c1d87fd2de8b03684baed87aa6f))
* reflection type level arithmetic ([#152](https://github.com/Quantinuum/guppyalgos/issues/152)) ([6d0ef48](https://github.com/Quantinuum/guppyalgos/commit/6d0ef4888b39fa0b3d2c34431680f60fde1cd43d))
* use guppylang built-in tan for ComparatorBasedRz ([#159](https://github.com/Quantinuum/guppyalgos/issues/159)) ([c2bf4e7](https://github.com/Quantinuum/guppyalgos/commit/c2bf4e7f540e12e89040d2e50baa416091f3de3b))

## [0.2.0](https://github.com/Quantinuum/guppyalgos/compare/v0.1.0...v0.2.0) (2026-10-21)


### ⚠ BREAKING CHANGES

* add max_attempts to ComparatorBasedRz ([#78](https://github.com/Quantinuum/guppyalgos/issues/78))

### Features

* add max_attempts to ComparatorBasedRz ([#78](https://github.com/Quantinuum/guppyalgos/issues/78)) ([390b5b5](https://github.com/Quantinuum/guppyalgos/commit/390b5b52b864e16a1d058f4f02470ee1638f3e71))
* Add testing module to package ([#30](https://github.com/Quantinuum/guppyalgos/issues/30)) ([7a2cc17](https://github.com/Quantinuum/guppyalgos/commit/7a2cc17f2bab9b4c0c6f625e7b17daabbcad7906))
* add unitary modifier testing helper ([#76](https://github.com/Quantinuum/guppyalgos/issues/76)) ([1ae3f99](https://github.com/Quantinuum/guppyalgos/commit/1ae3f99e1ae5f1d498acb7f7740ea53beea4fcd8))
* mark ghz state prep as unitary ([#39](https://github.com/Quantinuum/guppyalgos/issues/39)) ([688fb9c](https://github.com/Quantinuum/guppyalgos/commit/688fb9ccedf77efa6a057888046f3a67c11095f8))
* Multicontrolled Function ([0ca581e](https://github.com/Quantinuum/guppyalgos/commit/0ca581ef60e749d9a42f1fc6b5eee79eba36a1b6))


### Bug Fixes

* correct the ancilla offsets of the log-depth Toffoli ladder ([#66](https://github.com/Quantinuum/guppyalgos/issues/66)) ([e974ae6](https://github.com/Quantinuum/guppyalgos/commit/e974ae6956549d956a5b802baca6414ae97bc835))
* Fix n=1 ripple-carry adders ([#55](https://github.com/Quantinuum/guppyalgos/issues/55)) ([c14bb2d](https://github.com/Quantinuum/guppyalgos/commit/c14bb2da05b59c5428a7362ab2202f944df0b42a))
* n = 1 case in the Cuccaro comparator ([#73](https://github.com/Quantinuum/guppyalgos/issues/73)) ([844f483](https://github.com/Quantinuum/guppyalgos/commit/844f483cfefe8071d5a8de4bf142acc1228168a5))
* remove discard_zero for coinflip compatibility ([#61](https://github.com/Quantinuum/guppyalgos/issues/61)) ([7f9b1f5](https://github.com/Quantinuum/guppyalgos/commit/7f9b1f57a3868f1df95cff1842e20d70cec9d43d))
* remove the relative phase of the controlled Cuccaro adder daggers at n = 2 ([#68](https://github.com/Quantinuum/guppyalgos/issues/68)) ([08e0e6e](https://github.com/Quantinuum/guppyalgos/commit/08e0e6e0274e34169ff5f2d9a05f5d053f12845e))
* return the target of temp_and_uncompute to |0&gt; ([#71](https://github.com/Quantinuum/guppyalgos/issues/71)) ([18ab27f](https://github.com/Quantinuum/guppyalgos/commit/18ab27f2b6f3321d52dbc6c442b57e0cf85ad9fb))
* support unary iteration over 2 items ([#101](https://github.com/Quantinuum/guppyalgos/issues/101)) ([f6e7d05](https://github.com/Quantinuum/guppyalgos/commit/f6e7d05ac199d5f75ead9bcfa47ff81a4f3c99f6))
* sync internal ([#85](https://github.com/Quantinuum/guppyalgos/issues/85)) ([f717be0](https://github.com/Quantinuum/guppyalgos/commit/f717be05a62edf954e45d9c808c802f469839ee3))


### Performance Improvements

* optimize multiplier ([#10](https://github.com/Quantinuum/guppyalgos/issues/10)) ([6fed6d6](https://github.com/Quantinuum/guppyalgos/commit/6fed6d69a20477a4811c57dc4bc231b81b9661a7))
* Use T-depth 1 construction for temporary AND ([#75](https://github.com/Quantinuum/guppyalgos/issues/75)) ([b5ff14e](https://github.com/Quantinuum/guppyalgos/commit/b5ff14eb032250e58675e634353a8c278128c7cf))


### Documentation

* clarify contribution guidance ([#42](https://github.com/Quantinuum/guppyalgos/issues/42)) ([8125d6e](https://github.com/Quantinuum/guppyalgos/commit/8125d6eef20bcaef707235d4832a2f4bcca1ba19))
* clarify library structure ([94ab7ac](https://github.com/Quantinuum/guppyalgos/commit/94ab7ace78daef83b851a23ade5b2891bc50a3d4))
* expand algorithm guides ([b010cfd](https://github.com/Quantinuum/guppyalgos/commit/b010cfdc88d20defdb76a1179091c41f2eb2b3b4))
* fix README links for PyPI ([#102](https://github.com/Quantinuum/guppyalgos/issues/102)) ([bee5f7f](https://github.com/Quantinuum/guppyalgos/commit/bee5f7f0fd4804aac72abf30a595f324fa70bf78))
* improve block encoding demo ([13efd85](https://github.com/Quantinuum/guppyalgos/commit/13efd85ff58e347c30d51a5131642dc87165d2e5))
* polish phase estimation examples ([72d4892](https://github.com/Quantinuum/guppyalgos/commit/72d4892611b1cff35350ce7cc49241375e7672ac))
* update old CQCL URL and center equations ([da9f8a6](https://github.com/Quantinuum/guppyalgos/commit/da9f8a6beeed3b647f4db2ffe525b83ce5b0a36f))

## 0.1.0 (2026-09-11)


### Features

* arithmetic notebook ([af73056](https://github.com/Quantinuum/guppyalgos/commit/af730569c248c8ba0f8a536429232218f642c7ab))
* prepare initial public release ([c73809e](https://github.com/Quantinuum/guppyalgos/commit/c73809e83c0c40171abd397794cad2295f9c8653))


### Bug Fixes

* annotate Guppy regression test for type checking ([f9a78fc](https://github.com/Quantinuum/guppyalgos/commit/f9a78fc4ad9e78b36a38ef3f5fd54892a84893b9))
* use compatible test helper imports in notebooks ([69b334c](https://github.com/Quantinuum/guppyalgos/commit/69b334cbc9be18f8fa8519e8fc71d23268afd35a))


### Documentation

* add citation authors ([1cf924e](https://github.com/Quantinuum/guppyalgos/commit/1cf924e44a0590124919de8be9f15f34f9fe3230))
* add citation authors ([70507d4](https://github.com/Quantinuum/guppyalgos/commit/70507d4233389ca4902dd8dff76943b60b046eb6))
* add concise readme and contributing guide ([8715c46](https://github.com/Quantinuum/guppyalgos/commit/8715c460a343247268969307f1006f0e92e907c2))
* add quantum routine testing guide ([b802df3](https://github.com/Quantinuum/guppyalgos/commit/b802df383d0ad3ffff9c60ec11795866f079d3b5))
* expand algorithm guides and add block encoding demo ([ff5fd0b](https://github.com/Quantinuum/guppyalgos/commit/ff5fd0b485c4c0730f28c38b7c31eedc5a3829e8))
* expand introductory notebooks and polish user guide ([f072d0e](https://github.com/Quantinuum/guppyalgos/commit/f072d0ebf2dd9dfb40cc7cdd6ad6f3ace1ca5423))
* fix arithmetic notebook build and links ([84adadc](https://github.com/Quantinuum/guppyalgos/commit/84adadcf9f6db8586f55a1cd23d211e4b0d216e9))
* refresh algorithm demos and expand user guide ([a0e0a47](https://github.com/Quantinuum/guppyalgos/commit/a0e0a478d41799c455dfa77fe70e2d32622c7c05))
* simplify release publishing guidance ([0658f88](https://github.com/Quantinuum/guppyalgos/commit/0658f88666b7a5cb5c90ee29273701fd9facf3e0))

## Changelog

## Unreleased

Preparing the first public release, `0.1.0`.

- Reusable quantum arithmetic and circuit primitives.
- State preparation, measurement, QROM, and block encoding.
- Hamiltonian simulation and phase estimation.
- Example notebooks and API documentation.

The public API may change before version `1.0.0`. Breaking changes will be
identified in release notes. Version `0.0.0` is an unpublished bootstrap value.
