These steps are for a Ryzen AI NPU. With an NVIDIA or AMD graphics card
instead, see [On a GPU with Ollama](Running-on-a-GPU).

1. Install Lemonade Server on Windows and download an NPU model. The default is
   `Qwen3.5-4B-NPU` (see [Choosing a model](Choosing-a-Model)):
    ```powershell
    lemonade pull Qwen3.5-4B-NPU
    ```
   With 32 GB of RAM, `Qwen3.5-9B-GGUF` on the laptop's graphics chip passes
   more of the benchmark's tasks: see [GGUF models on the graphics
   chip](Choosing-a-Model#gguf-models-on-the-graphics-chip).

2. From WSL, let Linux reach Lemonade on Windows' `localhost`. Add this to
   `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown` in PowerShell and
   reopen WSL:
    ```ini
    [wsl2]
    networkingMode=mirrored
    ```
   (Skip this step if you run Hearth natively on Windows.)

3. Install and check the setup:
    ```bash
    uv sync
    uv run hearth --doctor
    ```

4. Start chatting:
    ```bash
    uv run hearth                      # interactive
    uv run hearth -p "summarize README.md"   # one prompt, then exit
    ```
   To use the model, or Hearth's whole agent, from VS Code's chat instead, see
   [In VS Code](VS-Code).
