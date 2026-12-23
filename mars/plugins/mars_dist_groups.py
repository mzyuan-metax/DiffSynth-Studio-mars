"""Mars HTHPCC 兼容插件：new_group 式并行组建模（绕过 hccl split_group 缺口）。

背景（真卡探针结论，见 mars/OPS.md §3）：
- hcPyTorch c10d 的 hccl 后端在 `ProcessGroup::split_group`（torch.distributed
  device_mesh 子通信群拆分的内部路径，distributed_c10d.py:6270）SIGSEGV；
- 而 world PG / `new_group` 子群 / all_reduce / all_to_all 均真卡可用
  （前提：`torch.cuda.set_device(LOCAL_RANK)`）；
- vllm-omni 的 USP（Ulysses 序列并行）即以 `torch.distributed.new_group(ranks)`
  模式构建 SP 子群（parallel_state.py），本插件沿用同一模式。

做法：把 diffsynth `core/distributed/context.py` 的 `init_device_mesh` 替换为
new_group 等价实现，构建 (cfg, sequence) 二维网格：
- rank r 的坐标：cfg 维 i = r // sp_size，sequence 维 j = r % sp_size；
- `mesh["cfg"]` = 同 sequence 坐标、跨 cfg 坐标的 strided  ranks 群
  （CFG 并行：同一样本的正/负支）；
- `mesh["sequence"]` = 同 cfg 坐标的 contiguous ranks 群（Ulysses SP）；
- new_group 为集合调用：全部 rank 按固定顺序（先 cfg 后 sequence）进入每次创建。

返回对象实现 diffsynth 消费面所需的 DeviceMesh API 子集：
`mesh[name].get_group()`、`mesh[name].size()`、`mesh.get_group()`、
`dist.get_process_group_ranks(group)`。不修改上游源码（import 本模块即生效）。

用法：
    import mars_dist_groups  # 在构建 pipeline 前 import（本目录加入 sys.path 即可）
"""
import torch.distributed as dist

__all__ = ["install", "MarsAxisMesh", "MarsShimMesh"]


class MarsAxisMesh:
    """DeviceMesh 单维子网格的 API 子集。"""

    def __init__(self, pg, size, name):
        self._pg = pg
        self._size = size
        self._name = name

    def get_group(self):
        return self._pg

    def size(self):
        return self._size

    def __repr__(self):
        return f"<MarsAxisMesh {self._name} size={self._size}>"


class MarsShimMesh:
    """init_device_mesh 返回值的 API 子集（按名索引维）。"""

    def __init__(self, axes_by_name, shape):
        self._axes = axes_by_name
        self._shape = tuple(shape)

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._axes[key]
        raise NotImplementedError(f"MarsShimMesh: int dim indexing not needed/implemented (got {key!r})")

    def get_group(self):
        return dist.group.WORLD

    @property
    def shape(self):
        return self._shape

    def __repr__(self):
        return f"<MarsShimMesh shape={self._shape} axes={list(self._axes)}>"


def _mars_init_device_mesh(device_type, mesh_shape, mesh_dim_names=None, **kwargs):
    """new_group 版 init_device_mesh：仅支持 diffsynth build_axes 的 (cfg, sequence) 二维网格。"""
    names = tuple(mesh_dim_names) if mesh_dim_names else tuple(f"dim{i}" for i in range(len(mesh_shape)))
    shape = tuple(mesh_shape)
    if len(shape) != 2:
        raise NotImplementedError(f"MarsShimMesh: only 2-D meshes supported (got {shape})")
    cfg_size, sp_size = shape
    world = dist.get_world_size()
    rank = dist.get_rank()
    if world % (cfg_size if cfg_size else 1) != 0:
        raise ValueError(f"world size {world} not divisible by cfg size {cfg_size}")

    # 集合调用顺序固定：先 cfg 群（strided），后 sequence 群（contiguous）。
    cfg_pg, seq_pg = None, None
    for s in range(sp_size):
        ranks = list(range(s, world, sp_size))
        g = dist.new_group(ranks)
        if rank in ranks:
            cfg_pg = g
    for i in range(cfg_size):
        ranks = list(range(i * sp_size, (i + 1) * sp_size))
        g = dist.new_group(ranks)
        if rank in ranks:
            seq_pg = g

    axes = {
        names[0]: MarsAxisMesh(cfg_pg, cfg_size, names[0]),
        names[1]: MarsAxisMesh(seq_pg, sp_size, names[1]),
    }
    return MarsShimMesh(axes, shape)


def _install_pg_wrapper():
    """包裹 dist.init_process_group：剥离 device_id  kwarg。

    真卡探针结论（mars/OPS.md §3）：`init_process_group(backend="nccl", device_id=...)`
    初始化后，任何后续 `new_group` 子群创建 SIGSEGV（_new_process_group_helper 内）；
    不传 device_id（调用方已自行 torch.cuda.set_device）则 new_group / 子群
    all_reduce / singleton 群全部正常。diffsynth init_parallel 传了 device_id，故剥离。
    """
    if getattr(dist.init_process_group, "_mars_no_device_id", False):
        return
    orig = dist.init_process_group

    def patched(*args, **kwargs):
        kwargs.pop("device_id", None)
        return orig(*args, **kwargs)

    patched._mars_no_device_id = True
    dist.init_process_group = patched


def install():
    """打补丁：init_device_mesh → new_group 实现 + init_process_group 剥离 device_id。幂等。"""
    import diffsynth.core.distributed.context as ctx
    if getattr(ctx.init_device_mesh, "_mars_shim", False):
        return
    ctx.init_device_mesh = _mars_init_device_mesh
    ctx.init_device_mesh._mars_shim = True
    _install_pg_wrapper()


install()