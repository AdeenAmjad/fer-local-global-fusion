# CELL 1 - setup: GPU check, earlier results, dataset
import torch, glob, os, shutil, subprocess, hashlib
if not torch.cuda.is_available():
    raise SystemExit("NO GPU: right panel > Session options > Accelerator > GPU, then run again.")
print("GPU OK:", torch.cuda.get_device_name(0))
os.chdir("/kaggle/working")
for d in glob.glob("/kaggle/input/**/results", recursive=True):   # continue an unfinished chunk
    if os.path.isdir(d): shutil.copytree(d, "results", dirs_exist_ok=True)
print("Earlier finished runs:", sorted(p.split("/")[1] for p in glob.glob("results/*/result.json")))
found = glob.glob("/kaggle/input/**/fer2013.csv", recursive=True)
if found:
    DATA = found[0]
else:
    subprocess.run("wget -q -O /tmp/fer.tar.gz https://huggingface.co/datasets/JimmyUnleashed/FER-2013/resolve/main/fer2013.tar.gz"
                   " && tar -xzf /tmp/fer.tar.gz -C /tmp", shell=True, check=True)
    DATA = glob.glob("/tmp/**/fer2013.csv", recursive=True)[0]
md5 = hashlib.md5(open(DATA, "rb").read()).hexdigest()
print("Dataset:", DATA, "| official file" if md5 == "f8428a1edbd21e88f42c73edd2a14f95" else "| md5 " + md5)
subprocess.run("pip -q install timm", shell=True)
