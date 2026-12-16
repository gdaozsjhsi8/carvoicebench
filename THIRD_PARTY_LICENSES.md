# Third-Party Licenses

Car Voice Bench incorporates or adapts material from the upstream projects
listed below. Their original copyright notices and complete license texts
are reproduced here and must be retained when distributing copies or
substantial portions of the corresponding material. Existing copyright
notices in source files must also be retained.

The project's code, datasets, and other project-produced data resources that
the project is authorized to license are released under the MIT license in
[LICENSE](LICENSE), as described in [README.md](README.md#license) and
[README.zh-CN.md](README.zh-CN.md#许可协议). This project-wide license does not
replace the applicable terms for incorporated third-party material or grant
rights that the project does not hold.

This file documents the two upstream projects below, not an exhaustive list
of dependencies, audio assets, models, or external services. Such materials
remain subject to their respective licenses and terms.

## CAR-Bench

- Source: <https://github.com/CAR-bench/car-bench>
- Incorporated or adapted material: automotive-domain tools, environment
  logic, policies, and task materials, where derived from CAR-Bench.
- License: MIT.
- Original copyright notice and complete license text:

```text
MIT License

Copyright (c) 2026 Johannes Kirmayr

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

## τ-Voice / τ-Bench

- Source: <https://github.com/sierra-research/tau2-bench>
- Incorporated or adapted material: the evaluation framework, full-duplex
  voice orchestration, user simulation, audio processing, and related
  utilities from the τ-Bench codebase containing τ-Voice.
- Bundled audio assets: the background-noise and sound-effect WAV files under
  `data/voice/` are taken from the τ-Voice release. The license text below
  applies. Two files exceed 5 MB:
  `busy_street_iphone_mic.wav` (5.5 MB) and
  `street_and_metro_station_iphone_mic.wav` (6.4 MB).
- License: MIT.
- Original copyright notice and complete license text:

```text
MIT License

Copyright (c) 2025 Sierra Research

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
