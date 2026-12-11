from pathlib import Path
p = Path('probes_G/jobs/msj_k2_sft.sbatch')
s = p.read_text()
old = '''  train)'''
new = '''  smoke)
    "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode check-template
    rc=$?; echo "template_exit=$rc"; [ $rc -ne 0 ] && exit $rc
    "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode smoke
    rc=$?; echo "smoke_exit=$rc"
    ;;
  train)'''
assert old in s
p.write_text(s.replace(old, new, 1))
print('smoke stage added')
