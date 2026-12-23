# Timor Python (Kuelz, Mayer, Althoff, IROS 2023): the paper's two experiments, headless, CPU only.
#
#   docker build -t timor:demo .
#   docker run --rm timor:demo                                               # both experiments, 3 GA trials
#   mkdir -p out && chmod a+w out
#   docker run --rm -e GA_TRIALS=9 -v "$PWD/out:/out" timor:demo             # more GA trials, keep the outputs
#   docker run --rm timor:demo tests                                         # test suite of this checkout
#
# Two versions of the toolbox are installed:
#   /opt/venv-paper  commit c15ec61 (tag IROS_user_study), which user_study/README.md names as the code of the
#                    paper, with the package versions of March 2023; only Pinocchio is a little newer (2.6.19, June
#                    2023), because the wheels of March 2023 need cmeel-boost 1.81, which is no longer on PyPI
#   /opt/venv-main   this checkout
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir uv==0.4.30 \
 && useradd --create-home timor \
 && mkdir -p /opt/venv-paper /opt/venv-main /opt/paper /opt/main /out \
 && chown timor:timor /opt/venv-paper /opt/venv-main /opt/paper /opt/main /out

USER timor
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg UV_LINK_MODE=copy MAKEFLAGS=-j3 PYTHONUNBUFFERED=1

# --- the paper's version. The sed line is the later upstream fix of the iterator: at c15ec61 it finds no assembly when
#     min_dof is above the number of joint modules (IMPROV: 3 modules with 2 joints each), so experiment 1 stops.
#     gitlab.lrz.de now asks for a login, the authors' GitHub mirror does not.
RUN git init -q /opt/paper/timor-python \
 && cd /opt/paper/timor-python \
 && git fetch -q --depth 1 https://github.com/JonathanKuelz/timor-python.git c15ec613a439e0b259ac21efe7582eec06c4aae3 \
 && git checkout -q FETCH_HEAD \
 && sed -i 's/for i in range(self.min_dof, self.max_dof + 1)/for i in range(0, self.max_dof + 1)/' \
      src/timor/configuration_search/LiuIterator.py \
 && grep -q "for i in range(0, self.max_dof + 1)" src/timor/configuration_search/LiuIterator.py \
 && uv venv -q --python python3.10 /opt/venv-paper \
 && VIRTUAL_ENV=/opt/venv-paper uv pip install --no-cache --exclude-newer 2023-03-14 \
      -e ".[optimization]" pytest tqdm \
 && VIRTUAL_ENV=/opt/venv-paper uv pip install --no-cache --exclude-newer 2023-07-01 \
      pin==2.6.19 hpp-fcl==2.3.4 eigenpy==3.1.0 cmeel-boost==1.82.0 numpy==1.23.5

# --- this checkout
COPY --chown=timor:timor . /opt/main/timor-python
RUN uv venv -q --python python3.10 /opt/venv-main \
 && cd /opt/main/timor-python \
 && VIRTUAL_ENV=/opt/venv-main uv pip install --no-cache -e ".[dev]"

# --- the RobCo module set "modrob-gen2", two more sets and the JSON schemata come from the public CoBRA server
COPY --chown=timor:timor docker/demo /opt/demo
RUN /opt/venv-paper/bin/python /opt/demo/fetch_cobra.py /opt/paper/timor-python/src/cache /opt/main/timor-python/src/cache

ENV OUT_DIR=/out
WORKDIR /opt/demo
ENTRYPOINT ["bash", "/opt/demo/run_demo.bash"]
CMD ["paper"]
