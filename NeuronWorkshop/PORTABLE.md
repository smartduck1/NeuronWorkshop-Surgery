# Take Neuron Workshop 208 to another machine

[Start](README.md) · [Model formats](FORMATS.md) · [Experiments](WORKBENCH.md) · [Commands](COMMANDS.md)

## Pick what to send

| Recipient | File to keep | What else they need |
|---|---|---|
| Windows x86-64 | `NeuronWorkshop-208-Windows-x64-CPU.zip` | Writable disk space, compatible processor and local browser |
| GNU/Linux x86-64 | `NeuronWorkshop-208-Linux-x64-CPU.tar.gz` | Recent glibc Linux on x86-64 and a browser for Studio |
| GNU/Linux AArch64 | `NeuronWorkshop-208-Linux-arm64-CPU.tar.gz` | Recent glibc Linux on ARM64 and a browser for Studio |
| Python user | `NeuronWorkshop-208.zip` or the `py3-none-any.whl` | Standard CPython 3.10 or later and compatible packages |
| Offline Python user | A matching [setup kit](#prepare-a-custom-offline-kit) | Standard CPython with `venv` and `ensurepip` |
| Single-file browser edition | `NeuronWorkshop-208-Browser.html` | Recent browser with WebAssembly, local workers and downloads. [Read the browser guide](BROWSER.md). |
| Pocket editor or a small test on a phone | `Pocket-Workshop-208.html` | A browser that opens local HTML, runs JavaScript and saves files |

The three CPU archives carry Python, the full Workshop source, examples, tests and a pinned set of CPU libraries. Extract one matching the target computer. There is no need to copy the developer's home folder, download Dory, install llama.cpp or configure a cloud account. The smaller source ZIP carries code and examples. Its size excludes the Python runtime and dependency wheels. The browser edition has an embedded numerical runtime. Pocket is a much smaller single-file editor. Both use temporary browser storage while you work. Keep your downloaded projects.

If you share a tool, send the original distribution with the matching SHA-256 over a trusted channel. A used installation can contain private models, recovery patches and test inputs. Share it only after reviewing those files and your rights to distribute them.

## Check and launch a CPU archive

1. Compare the archive's SHA-256 against the matching entry in `SHA256SUMS` before executing bundled code. On Windows use `Get-FileHash -Algorithm SHA256 -LiteralPath .\NeuronWorkshop-208-Windows-x64-CPU.zip`. On Linux use `sha256sum NeuronWorkshop-208-Linux-x64-CPU.tar.gz` or substitute the ARM filename.
2. Extract **everything** to a short, writable path. Allow several GiB for the installation, then add working space for the model, export, temporary files and any recovery data. Use a filesystem that supports the size of your largest file. On Linux use `tar -xzf NeuronWorkshop-208-Linux-x64-CPU.tar.gz` with the matching archive name so permissions and internal links survive.
3. In the extracted directory, run **Verify Workshop.cmd** or `./verify-workshop.sh`. This checks every listed source and runtime file and ignores user files added later. It assumes the manifest itself came from a trusted archive.
4. Double-click **Open Workshop.cmd** or run `./open-workshop.sh`. Keep that terminal open. Use the full session link printed there if the browser does not open. Keep that link private. Use **End session** before moving or ejecting a drive.
5. Click **Run example**. Compare both branches. For your own model, use the input folder on **Projects**. Choose a file or directory, create a project and use **Overview → Check compatibility** before staging an edit.

Use the launchers at the **top level**. The copies inside `NeuronWorkshop` are the source-edition launchers and expect a separate interpreter. To work without a browser use `.\workshop.cmd` on Windows or `./workshop.sh` on Linux. The following examples use the Linux spelling.

```text
./workshop.sh doctor
./workshop.sh doctor --probe torch --probe onnxruntime
./workshop.sh doctor --audit
./workshop.sh verify --strict
./workshop.sh first-run ./CheckOne
./workshop.sh studio ./Workspace --inputs ./Models --no-open
```

`doctor` lists installed distributions. `--probe` imports the named backends in a child process. `--audit` attempts every installed, known backend and Workshop module. Use `--timeout` with a larger number of seconds on slow machines. An import check cannot tell you whether a particular architecture executes correctly. Run the supplied example and a real model trial.

### Where your work goes

- The CPU launchers default to `Workspace` beside the bundled runtime. The source and wheel default to `NeuronWorkshop/Workspace` under your home directory. Set `NEURON_WORKSHOP_WORKSPACE` or pass an explicit workspace folder to `studio` to change this. Default model and data inputs live in `Inputs` inside the workspace.
- From a terminal, paths resolve against your current directory unless a recipe or configuration states otherwise. A new output needs its own unused name. Keep projects and exports outside the verified source tree. For very large files, pass an existing input directory to `studio --inputs`.
- Keep input files stable during a session. Keep their relative layout when moving them. A project history contains edit data, evidence and references. Use [carry and resume](WORKBENCH.md#move-or-recover-a-project) for a self-contained move. Confirm the restored project on the new machine before retiring any copy.
- Third-party libraries can use the operating system's temp or profile folders. For portable media, leave free space on the host too. Keep a backup of the workspace, inputs and external assets. The bundle itself is replaceable.

## Use source or a wheel

Use a clean environment. Choose compatible CPU or GPU builds of the frameworks you actually need. The bundled edition targets CPU. Vendor GPU libraries, drivers, model-specific code, compilers and optional client runtimes such as Node and Java are separate.

From the extracted source directory, after activating a Python environment, run

```text
python -m pip install -r requirements.txt
python workshop.py verify --strict
python workshop.py doctor --probe numpy
python workshop.py studio
```

For the wheel, install the release file into your chosen environment. To get the full source folder back, unpack to a fresh location.

```text
python -m pip install neuron_workshop-208.0.0-py3-none-any.whl
neuron-workshop doctor
neuron-workshop unpack ./WorkshopSource
neuron-workshop studio
```

Optional dependencies are grouped in [pyproject.toml](pyproject.toml). From source, `python -m pip install ".[checkpoints,onnx]"` installs the application and these profiles. Check availability on your interpreter, OS and CPU. A profile selects libraries. It cannot supply missing model code or authorize a download of private assets.

| Profile | Typical task |
|---|---|
| `checkpoints` | Extra storage libraries, HDF5, MessagePack, low-precision types and TFLite schema |
| `torch` | Functional PyTorch edits, gradients and modules |
| `strata` | Decompress supported Strata data |
| `onnx`, `openvino`, `lite` | Use the corresponding model engines |
| `language` | Local Transformers, PEFT and tokenizers |
| `media` | Audio and image preparation |
| `research` | Numerical search, fitting and experiment support |
| `keras`, `flax` | Framework-specific import, export and tests |

A minimal installation still supports the core lesson, history, many tensor operations and local Studio. The tool library shows dependency information. Test the exact operation with your data and runtime. On another platform, an unavailable optional wheel can prevent installation of a whole profile. Start with the base and add compatible profiles individually.

## Prepare a custom offline kit

Run these commands **with standard CPython from source** on a computer matching the recipient's OS, architecture, Python minor version and ABI. Choose a recent compatible system library baseline. Use a new target directory. The first route explicitly allows pip to download binary wheels. The second uses a dedicated folder of trusted wheels, including NumPy and every dependency, one wheel per distribution.

```text
python workshop.py kit prepare ../OfflineKit --download --profile checkpoints --profile onnx
python workshop.py kit prepare ../LocalKit --wheels ../ApprovedWheels
python workshop.py kit check ../OfflineKit
```

Transfer the entire kit. Verify its outer archive hash independently. From its top folder use **Setup Workshop.cmd** on Windows or `sh ./setup-workshop.sh` on Linux or macOS. If needed set `NEURON_WORKSHOP_PYTHON` to the full executable path of the matching Python. For manual setup use

```text
python -I -B NeuronWorkshop/workshop.py kit check .
python -I -B NeuronWorkshop/workshop.py kit install . Installed
```

The installer checks file hashes, uses a temporary installer and creates `Installed` with a local virtual environment. It uses only the provided wheels during installation. Open the launcher in `Installed` and run `doctor --audit` there. Keep the kit to repeat setup elsewhere. The installed virtual environment still depends on the host Python. Move the original kit and reinstall when changing machines. `kit check --any-host` verifies integrity on a different host without promising compatibility.

## Offline browser Workshop

Open `NeuronWorkshop-208-Browser.html` directly in a recent browser. It carries its own Python runtime. Follow the [offline guide](BROWSER.md) to load a small model, recheck an experiment and move it to a desktop bundle. Use [workspace pack](WORKBENCH.md#bring-a-command-line-branch-into-studio) for a single CLI branch. Use `workspace save` for a full Studio workspace. Checkpoints and tests are private. Export a separate Model ZIP for the finished model.

## Pocket Workshop

Open the single HTML file locally. Start with **Try the example**, or select a single SafeTensors file, a C-order little-endian NPY v1/v2 file or a raw file with a byte map. Select a tensor, inspect actual stored values, branch, undo and download a new file. Editable storage is FP16, BF16, FP32 or FP64. Preserve the original file and download the notebook before closing the tab. Browser memory and file limits vary. Use the desktop editor for multi-file models, wider operation sets or large patches.

A notebook contains the edits and lineage. Reopen it with the identical source. Use `from-pocket` and `to-pocket` or the corresponding Studio actions to move supported projects in either direction. Re-run quality evidence in Studio. The generic browser editor cannot execute an arbitrary network. Its built-in task only evaluates its own example architecture. For a raw binary patch, verify the expected pin from a separate trusted source. Pocket accepts patches up to 64 MiB.

## Trust and troubleshooting

Studio listens on loopback. Use it on a trusted, single-user machine. Avoid forwarding its port or sharing a live URL. Treat the model, project, codecs, external processes, runner scripts, native libraries, arbitrary Python plans and file paths as trusted inputs. Inspect them before use. A digest checks exact contents against a known digest. It does not establish safety or authorship. For untrusted material use a separately isolated environment with no credentials or network.

The CPU wrappers request offline operation and suppress user Python paths. External programs are still capable of network access, file writes or excessive resource use. Keep process commands local and reviewed. Use `--trusted` only on known inputs that need it. Keep private calibration sets, recorded answers, history and recovery files away from public distribution.

| Symptom | First check |
|---|---|
| No window opens | Run the top-level launcher in a terminal. Open the full local link it prints. Check the server is still running. |
| Missing runtime or DLL | Confirm CPU architecture, archive contents and interpreter selection. Clear a stale `NEURON_WORKSHOP_PYTHON` override. Use `doctor --probe`. |
| Illegal instruction or native import crash | Use a framework build with a compatible CPU baseline in a separate environment. Probe backends individually. |
| Missing inputs | Check the printed input folder. Use actual files and directories in place of links. Refresh the list. |
| Long path or extraction failures | Use a short path and extract with an archive tool that preserves filenames. On Linux check execute permissions and internal links. |
| Model opens but inference fails | Check the [runtime](FORMATS.md), tokenizer, input shape, dtype and sidecar files. Test in the native engine. |
| Source verification fails after a Git checkout | Compare line endings and the trusted release ZIP in a fresh directory. Keep edited sources separate. |
| Export refused | Inspect the stored revision, required grade, file digests, validation exclusions, free space and destination. A refusal protects earlier work. |

The walkthrough and command builder also work from the extracted [local tour](START%20HERE.html). They can help with syntax even when a backend will not import.
