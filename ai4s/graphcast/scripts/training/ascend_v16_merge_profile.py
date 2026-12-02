"""Attach torch_npu 2.10 framework correlations to a copy of an exported device DB."""
import argparse
from pathlib import Path
import shutil
import sqlite3


def merge(capture, device_db, destination):
    import torch_npu
    from torch_npu.profiler.analysis._profiler_config import ProfilerConfig
    from torch_npu.profiler.analysis.prof_common_func._constant import Constant
    from torch_npu.profiler.analysis.prof_common_func._db_manager import TorchDb
    from torch_npu.profiler.analysis.prof_view.prepare_parse._fwk_pre_parser import (
        DbPreParser, TaskQueueParser, TorchOpParser)
    from torch_npu.profiler.analysis.prof_view.prof_db_parse._fwk_api_db_parser import FwkApiDbParser

    if torch_npu.__version__.split("+")[0] != "2.10.0":
        raise ValueError("requires the capture's torch_npu 2.10.0 parser")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with device_db.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
    params = {"profiler_path": str(capture), "output_path": str(destination.parent)}
    ProfilerConfig().load_info(str(capture))
    TorchDb().init(str(destination))
    try:
        dependencies = {}
        for label, parser in [(Constant.TORCH_OP_PARSER, TorchOpParser),
                              (Constant.TASK_QUEUE_PARSER, TaskQueueParser),
                              (Constant.DB_PRE_PARSER, DbPreParser),
                              (Constant.FWK_API_DB_PARSER, FwkApiDbParser)]:
            status, data = parser(label, params).run(dependencies)
            if status != Constant.SUCCESS:
                raise ValueError(f"original torch_npu parser failed: {label}")
            dependencies[label] = data
    finally:
        TorchDb().close()
    totals = "select count(*),sum(endNs-startNs) from TASK"
    with sqlite3.connect(device_db.resolve().as_uri()+"?mode=ro",uri=True) as before, sqlite3.connect(destination) as after:
        if before.execute(totals).fetchone() != after.execute(totals).fetchone():
            raise ValueError("device TASK inventory changed during framework merge")
        if not after.execute("select 1 from PYTORCH_API p join CONNECTION_IDS c on p.connectionId=c.id "
                             "join TASK t on c.connectionId=t.connectionId limit 1").fetchone():
            raise ValueError("merged database has no framework-to-device correlations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "device_db", "destination"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    merge(args.capture, args.device_db, args.destination)
