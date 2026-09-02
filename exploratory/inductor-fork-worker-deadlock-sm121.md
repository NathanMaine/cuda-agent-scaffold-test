# EXPLORATORY RESULT: not preregistered, found during Phase 1 run 1

torch 2.11.0+cu130, python 3.12.3, GB10 sm_121, aarch64: sequential torch.compile calls
in one process deadlocked on the 3rd compile (task 21_Sigmoid, trivial kernel). Process
state S, wchan futex_do_wait, GPU 0%. py-spy main-thread stack (abridged): threading
wait <- concurrent.futures result <- torch/_inductor/async_compile.py get_result/_wait_futures
<- generated module exec <- codecache load_by_key_path <- compile_fx. Child worker:
torch/_inductor/compile_worker --kind=fork --workers=20, alive but never returning.
Known failure class: fork-based worker pool in a CUDA-initialized process. Mitigation
applied: TORCHINDUCTOR_COMPILE_THREADS=1 plus per-task subprocess isolation.
Relevance to the paper: any evaluation harness that torch.compiles many tasks in one
long-lived process on this stack risks the same hang; worth checking whether their
faster-rate denominators were collected with the parallel compile pool enabled.
