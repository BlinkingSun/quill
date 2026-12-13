# Third-party notices

Quill is an independent Rust implementation. It contains no model weights. The projects below
are the references it was written against, or are the sources of algorithms, constants or test
data that appear in this repository.

## llama.cpp / ggml (MIT)

Quill's model graph for Inkling 2 Mini (`src/model/`), the DSpark drafter graph
(`src/model/draft.rs`), the weight-format decoders and the Q8_0 activation quantizer
(`src/kernels.rs`, `src/mat.rs`, `src/repack.rs`), the tokenizer pre-split regex
(`src/tokenizer.rs`) and the tool-call format (`src/toolcall.rs`) follow the llama.cpp
reference implementation, and are tested against its output bit for bit.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CORE-MATH `tanhf` (MIT)

`src/vmath.rs` reproduces, operation for operation, the correctly rounded single-precision
`tanhf` that glibc 2.41 ships, which glibc copied from the CORE-MATH project
(`src/binary32/tanh/tanhf.c`). The polynomial constants are that function's.

```
Copyright (c) 2022-2024 Alexei Sibidanov.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Arm Optimized Routines `expf` (MIT OR Apache-2.0 WITH LLVM-exception)

`src/vmath.rs` also reproduces the single-precision `expf` from Arm's Optimized Routines (the
implementation glibc ships): the same 32-entry table, polynomial and roundings. Used here
under the MIT option.

```
Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Inkling 2 Mini chat template (Apache-2.0)

`tests/data/inkling2_chat_template.jinja` is the chat template stored in the Inkling 2 Mini
GGUF (`tokenizer.chat_template`), by Thinking Machines, released under the Apache License 2.0.
It is used as test data. At run time Quill reads the template from the model file.

Inkling 2 Mini's weights are not part of this repository. Download them from their publisher
under their own license.

"Inkling" is a name of Thinking Machines. Quill is an independent project, not affiliated with
or endorsed by Thinking Machines.
