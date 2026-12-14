"""Run a resident engine in a subprocess and exchange batches over JSON lines."""
import json, os, subprocess, sys
from pathlib import Path

PROTOCOL = "@@SPARSESPEC@@"
LENGTHS = (0, 4, 8, 12)


class Worker:
    def __init__(self, root, k, args):
        self.log = (args.output / f"worker-{k}.log").open("w")
        self.process = None
        command = [sys.executable, "-O", str(Path(__file__).with_name("worker.py")),
                   "--k", str(k), "--batch", str(getattr(args, "batch", 32)), "--fraction", str(args.fraction), "--model", args.model]
        if args.fixture:
            command.append("--fixture")
        if getattr(args, "tokens", False):
            command.append("--tokens")
        if getattr(args, "trace", False):
            command.append("--trace")
        if getattr(args, "adaptive", False):
            command.append("--adaptive")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        try:
            self.process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
            if self.read() != {"ready": k}:
                raise RuntimeError(f"Invalid startup response from k={k}")
        except BaseException:
            self.close()
            raise

    def read(self):
        for line in self.process.stdout:
            if line.startswith(PROTOCOL):
                return json.loads(line.removeprefix(PROTOCOL))
            self.log.write(line)
        raise RuntimeError(f"Worker closed its output. Inspect {self.log.name}")

    def run(self, inputs, policy=None):
        self.process.stdin.write(json.dumps({"requests": inputs, **({"policy": policy} if policy else {})}) + "\n")
        self.process.stdin.flush()
        return self.read()

    def close(self):
        if self.process and self.process.poll() is None:
            try:
                self.process.stdin.write('{"stop":true}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        if self.process:
            self.process.stdin.close()
            self.process.stdout.close()
        self.log.close()
