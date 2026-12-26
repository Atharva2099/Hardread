set -euo pipefail
R=$1; cd "$R"; mkdir foulplay; cd foulplay
export RUSTUP_HOME=$R/foulplay/rustup CARGO_HOME=$R/foulplay/cargo UV_CACHE_DIR=$R/uvcache CARGO_BUILD_JOBS=4
curl -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o rustup-init
curl -fsSL https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init.sha256 | awk '{print $1"  rustup-init"}' | sha256sum -c -
chmod +x rustup-init; ./rustup-init -y --no-modify-path --profile minimal --default-toolchain 1.89.0 >/dev/null 2>&1
export PATH=$CARGO_HOME/bin:$PATH; cargo --version
git clone -q https://github.com/pmariglia/foul-play.git src; git -C src checkout -q 8f541f80f91f960603673796559f796b10ccf0fb
PY=$(readlink -f ../env2/bin/python); uv venv -q --python "$PY" env
uv pip install -q --python env/bin/python requests==2.33.0 websockets==14.1 python-dateutil==2.8.0 pip==24.2
env/bin/python -m pip install --no-cache-dir -q "poke-engine==0.0.48" --config-settings="build-args=--features poke-engine/gen4 --no-default-features" 2>&1 | tail -5
env/bin/python -c "import poke_engine; print('engine ok', poke_engine.__file__)"
cd src; ../env/bin/python run.py --help | cut -c1-150
echo FP_OK