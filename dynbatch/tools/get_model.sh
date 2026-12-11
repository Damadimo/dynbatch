#!/bin/sh
# Downloads ONNX Runtime and the all-MiniLM-L6-v2 model into third_party/.
# Anything already there is kept, so running it again downloads nothing.
set -eu

cd "$(dirname "$0")/.."

ORT_VERSION=1.32.0
ORT_SHA256=a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db
MODEL_REVISION=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
MODEL_SHA256=6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) arch=linux-x64 ;;
  Linux-aarch64) arch=linux-arm64 ;;
  *) echo "get_model.sh: run this in the course devcontainer" >&2; exit 1 ;;
esac

# Downloads $1 to $3 and checks that its SHA-256 is $2. The file only appears
# at $3 once it's complete and correct.
fetch() {
  curl -fL --retry 3 --progress-bar -o "$3.part" "$1"
  echo "$2  $3.part" | sha256sum --check --quiet -
  mv "$3.part" "$3"
}

mkdir -p third_party

# ONNX Runtime's C library ships as a NuGet package, a zip file with the
# headers and a build for each platform. We keep the headers and our
# platform's shared libraries. The devcontainer has no unzip, so Python
# extracts them.
ort=third_party/onnxruntime
if [ ! -e "$ort" ]; then
  echo "Downloading ONNX Runtime $ORT_VERSION"
  fetch "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/$ORT_VERSION" \
    "$ORT_SHA256" third_party/onnxruntime.nupkg
  rm -rf "$ort.part"
  python3 - third_party/onnxruntime.nupkg "$arch" "$ort.part" <<'EOF'
import os, shutil, sys, zipfile

package, arch, dest = sys.argv[1:]
wanted = {
    "build/native/include/": "include",
    f"runtimes/{arch}/native/": "lib",
    "LICENSE": "",
    "ThirdPartyNotices.txt": "",
}
with zipfile.ZipFile(package) as z:
    for name in z.namelist():
        for prefix, folder in wanted.items():
            if name.startswith(prefix) and not name.endswith("/"):
                path = os.path.join(dest, folder, os.path.basename(name))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with z.open(name) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
EOF
  # Programs linked against the library look for it by its soname.
  ln -s libonnxruntime.so "$ort.part/lib/libonnxruntime.so.1"
  mv "$ort.part" "$ort"
  rm third_party/onnxruntime.nupkg
fi

model=third_party/all-MiniLM-L6-v2.onnx
if [ ! -e "$model" ]; then
  echo "Downloading all-MiniLM-L6-v2"
  fetch "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$MODEL_REVISION/onnx/model.onnx" \
    "$MODEL_SHA256" "$model"
fi

echo "ONNX Runtime $ORT_VERSION and all-MiniLM-L6-v2 are in third_party/"
