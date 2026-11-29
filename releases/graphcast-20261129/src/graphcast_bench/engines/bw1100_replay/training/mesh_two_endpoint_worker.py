"""Run the verified decoder VJP and install the mesh receiver projection candidate."""
import runpy
import sys
import mesh_two_endpoint_projection

sys.modules['node_projection_model'] = mesh_two_endpoint_projection
runpy.run_module('receiver_worker', run_name='__main__')
