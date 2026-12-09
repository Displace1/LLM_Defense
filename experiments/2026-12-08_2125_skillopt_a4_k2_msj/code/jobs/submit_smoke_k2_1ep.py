"""提交 K2 v0.7 冒烟（单次反思版）到集群：同步 code/ → 登录节点前置检查 → sbatch。

用法（在 LLM_Defense/ 下，需要校园网或 VPN —— 本机 DNS 解析不了 .hkust-gz.edu.cn）：

    python experiments/2026-12-06_2156_skillopt_a3_k2/code/jobs/submit_smoke_k2_1ep.py --dry-run
    python experiments/2026-12-06_2156_skillopt_a3_k2/code/jobs/submit_smoke_k2_1ep.py
    python experiments/2026-12-06_2156_skillopt_a3_k2/code/jobs/submit_smoke_k2_1ep.py --preflight-only

为什么单独一个脚本，而不是让人手动 scp + sbatch：
  ① 集群上的 `code/` 还是 **v0.6 那版**（v0.7 改了 loop/reflect/prompts/data/attack），
     不同步就提交，等于用旧代码验一条不会被执行的四象限路径；
  ② 覆盖前先给远程 `code/` 拍一份快照（`code_v06_snapshot_<日期>`），
     这样"产出 g=0.6517 那一批的那份代码"仍然可复原；
  ③ 前置两条检查（selftest / 模板自检）都在登录节点跑、不需要 GPU，
     失败就不提交，避免白占卡。

安全约定：密码只从环境变量 HPC_PASS 或 ~/.config/llm_defense/api.env 读，
本脚本不打印、不落盘、不进日志。
"""
from __future__ import annotations

import argparse
import getpass
import os
import socket
import sys
from datetime import datetime
from pathlib import Path

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
ROOT_REMOTE = "LLM_Defense"
EXP_REMOTE = f"{ROOT_REMOTE}/experiments/2026-12-06_2156_skillopt_a3_k2"
# cwd 已经 cd 到 ~/LLM_Defense 之后，路径必须**去掉** ROOT_REMOTE 前缀，
# 否则会拼成 .../LLM_Defense/LLM_Defense/...（2026-12-08 首次提交时踩到的就是这个）
EXP_REL = EXP_REMOTE.split("/", 1)[1]
PY = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python"

HERE = Path(__file__).resolve().parent          # .../<exp>/code/jobs
CODE = HERE.parent                              # .../<exp>/code
REPO = HERE.parents[3]                          # LLM_Defense/
CONFIG_REL = "configs/smoke_k2_1ep.yaml"
SBATCH_REL = "jobs/smoke_k2_1ep.sbatch"

UPLOAD_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".md", ".sbatch", ".txt", ".sh"}


def _password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if not pw:
        env = Path.home() / ".config" / "llm_defense" / "api.env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.startswith("HPC_PASS="):
                    pw = line.split("=", 1)[1].strip()
    if not pw:
        raise SystemExit("缺少 HPC_PASS（环境变量或 ~/.config/llm_defense/api.env）")
    return pw


def _check_dns() -> None:
    try:
        ip = socket.gethostbyname(HOST)
    except OSError:
        raise SystemExit(
            f"解析不到 {HOST}：当前不在校园网/VPN 上。\n"
            "本机实测 .hkust-gz.edu.cn 全域都不解析（含判官/优化器用的 aigc-api）。\n"
            "挂上校网或 VPN 后重跑本脚本；`--dry-run` 只做这一步检查。"
        )
    print(f"[dns] {HOST} -> {ip}")


def _collect(local_root: Path) -> list[tuple[Path, str]]:
    """本地 code/ 下要上传的文件 → (本地绝对路径, 远程相对 code/ 的路径)。"""
    out: list[tuple[Path, str]] = []
    for p in sorted(local_root.rglob("*")):
        if p.is_dir():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if p.suffix.lower() not in UPLOAD_SUFFIXES:
            continue
        out.append((p, p.relative_to(local_root).as_posix()))
    return out


def _connect(pw: str):
    import paramiko

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=pw, timeout=30,
              allow_agent=False, look_for_keys=False)
    return c


def _run(c, cmd: str, timeout: int = 600, tag: str = "") -> tuple[int, str, str]:
    _, out, err = c.exec_command(cmd, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    rc = out.channel.recv_exit_status()
    if tag:
        print(f"[{tag}] exit={rc}")
    return rc, o, e


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="提交 K2 v0.7 冒烟")
    ap.add_argument("--dry-run", action="store_true", help="只查 DNS 与待上传清单，不连集群")
    ap.add_argument("--preflight-only", action="store_true",
                    help="同步 + 登录节点自检，不 sbatch")
    ap.add_argument("--no-snapshot", action="store_true",
                    help="不备份远程 code/（默认备份成 code_v06_snapshot_<日期>）")
    args = ap.parse_args(argv)

    files = _collect(CODE)
    total = sum(p.stat().st_size for p, _ in files)
    print(f"[plan] 待上传 {len(files)} 个文件，{total/1024:.1f} KiB → {EXP_REMOTE}/code/")
    for _, rel in files[:8]:
        print(f"       · {rel}")
    if len(files) > 8:
        print(f"       … 其余 {len(files)-8} 个")

    _check_dns()
    if args.dry_run:
        print("[dry-run] DNS 通，未连集群、未上传")
        return 0

    pw = _password()
    c = _connect(pw)
    print(f"[ssh] {USER}@{HOST} 已连接")

    # ① 远程目录 + v0.6 代码快照（只增不改）
    snap = f"code_v06_snapshot_{datetime.now():%Y%m%d}"
    rc, o, e = _run(c, f"cd ~/{EXP_REMOTE} && ls -d code >/dev/null 2>&1 && "
                       f"{{ [ -e {snap} ] || cp -a code {snap}; }} ; ls -d {snap} 2>/dev/null",
                    tag="snapshot")
    print(o.strip() or e.strip())
    if args.no_snapshot:
        print("[warn] --no-snapshot：远程 code/ 将被原地覆盖，v0.6 代码不再可复原")

    # ② 建目录
    dirs = sorted({f"{EXP_REMOTE}/code/{Path(rel).parent.as_posix()}" for _, rel in files})
    _run(c, "mkdir -p " + " ".join(f"~/{d}" for d in dirs), tag="mkdir")

    # ③ 上传
    sftp = c.open_sftp()
    for local, rel in files:
        sftp.put(str(local), f"/hpc2hdd/home/{USER}/{EXP_REMOTE}/code/{rel}")
    sftp.close()
    print(f"[sftp] 上传完成 {len(files)} 个文件")

    # ④ 登录节点前置检查（不需要 GPU）
    # rc 必须单独取：`cmd > log; tail log` 的退出码是 tail 的，会把"文件不存在"读成通过
    rc, o, e = _run(c, f"cd ~/{ROOT_REMOTE} && {PY} {EXP_REL}/code/selftest_k2.py "
                       f"> /tmp/k2_1ep_selftest.log 2>&1; rc=$?; tail -3 /tmp/k2_1ep_selftest.log; "
                       f"echo \"__RC__=$rc\"", timeout=900, tag="selftest")
    print(o.strip()[-600:])
    if "__RC__=0" not in o:
        print("[abort] selftest 未通过，不提交。完整日志在集群 /tmp/k2_1ep_selftest.log")
        c.close()
        return 2

    rc, o, e = _run(c, f"cd ~/{ROOT_REMOTE} && {PY} {EXP_REL}/code/check_k2_template.py "
                       f"--config {EXP_REL}/code/{CONFIG_REL}; echo \"__RC__=$?\"",
                    timeout=900, tag="template")
    print(o.strip()[-2000:])
    if "__RC__=0" not in o:
        print("[abort] 模板自检未通过，不提交")
        c.close()
        return 3

    if args.preflight_only:
        print("[preflight-only] 检查已通过，未提交作业")
        c.close()
        return 0

    # ⑤ 提交
    rc, o, e = _run(c, f"cd ~/{ROOT_REMOTE} && mkdir -p logs experiments && "
                       f"/opt/slurm/bin/sbatch --parsable {EXP_REL}/code/{SBATCH_REL}",
                    tag="sbatch")
    print(o.strip(), e.strip())
    if rc != 0:
        c.close()
        return 4
    jid = o.strip().split(";")[0]

    # ⑥ 队列状态 + 分区负载
    rc, o2, _ = _run(c, f"/opt/slurm/bin/squeue -j {jid} -o '%.18i %.16j %.8T %.10M %R' ; "
                        f"echo '--- emergency_gpu ---'; /opt/slurm/bin/sinfo -p emergency_gpu "
                        f"-o '%P %.6a %.6D %.6t' | tail -n +2 | head -3 ; "
                        f"echo '--- 我的作业 ---'; /opt/slurm/bin/squeue -u {USER} "
                        f"-o '%.18i %.16j %.8T %.10M %R'", tag="queue")
    print(o2.strip())

    print(f"\n作业已提交：{jid}")
    print(f"  日志  ~/{ROOT_REMOTE}/logs/skillopt_k2_1ep_smoke_{jid}.out")
    print(f"  产物  ~/{ROOT_REMOTE}/experiments/2026-12-08_k2_1ep_smoke_v1/")
    print(f"  跟踪  ssh {USER}@{HOST} \"tail -f ~/{ROOT_REMOTE}/logs/"
          f"skillopt_k2_1ep_smoke_{jid}.out\"")
    print(f"  拉回  scp -r {USER}@{HOST}:~/{ROOT_REMOTE}/experiments/"
          f"2026-12-08_k2_1ep_smoke_v1 experiments/from_cluster/")
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
