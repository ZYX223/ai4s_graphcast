"""Start the same mesh double-endpoint training worker with both decoder LNs."""
import runpy
import second_edge_ln
second_edge_ln.install()
runpy.run_module('mesh_two_endpoint_worker',run_name='__main__')
