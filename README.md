# numkit/ode

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

Ordinary differential equation (ODE), delay differential equation (DDE), and boundary-value problem (BVP) solvers for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value`, `numkit_sys`, and `stem::ode`.

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **Solver Options (`include/numkit/ode.hpp`)**: `odeset` and `odeget` for constructing, merging, and querying canonical ODE option structures (`RelTol`, `AbsTol`, `MaxStep`, `InitialStep`, `Refine`, `NormControl`, `Stats`, and related fields) with unambiguous case-insensitive prefix lookup.
- **Explicit Runge-Kutta Integrators**: `ode45` (Dormand-Prince 5(4) with dense output) and `ode23` (Bogacki-Shampine 3(2) with FSAL), supporting both `FnHandle` C++ callbacks and `PluginContext` runtime function handles.
- **Embedded Solver Suite**: Includes embedded `.m` implementations for `ode45`, `ode23`, `ode23s`, `dde23`, `ode15i`, and `bvp4c`.

---

## Building & Testing

CMake target: `numkit_ode` (alias `numkit::ode`), test binary: `numkit_ode_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
