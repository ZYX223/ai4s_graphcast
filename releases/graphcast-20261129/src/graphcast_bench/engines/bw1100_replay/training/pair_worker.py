"""Use the frozen hybrid backend; capture comparable host diagnostics outside timing."""
import json
import os
from pathlib import Path

import hybrid_worker
from graphcast_bench.training import entry

def install(output, candidate):
    from graphcast_bench.training import runner as r
    if os.environ['MESH_BOUNDARY_SAVE'] == '1':
        from midpoint import install_boundary
        install_boundary(output)
        import boundary_routes
        boundary_routes.original_install = hybrid_worker.original_install
        boundary_routes.install_routes(output, candidate)
    else:
        hybrid_worker.install_routes(output, candidate)
    from node_projection_model import install as install_projection
    install_projection(output)
    original = r.record_update_diagnostics
    def diagnostics(row, params, grads, previous_flat, args, context):
        final = original(row, params, grads, previous_flat, args, context)
        # Both diagnostics run after train-update-* has ended.
        r.np.save(output / ('grad-%02d.npy' % row['update']), r.flatten(r.tree_numpy(grads)), allow_pickle=False)
        r.np.save(output / ('delta-%02d.npy' % row['update']), final - previous_flat, allow_pickle=False)
        return final
    r.record_update_diagnostics = diagnostics

if __name__ == '__main__':
    hybrid_worker.original_install = entry.install_remat
    entry.install_remat = install
    entry.main()
