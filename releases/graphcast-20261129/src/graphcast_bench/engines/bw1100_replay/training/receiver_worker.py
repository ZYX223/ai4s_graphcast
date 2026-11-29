"""Add both cross-graph projections to the unmodified mesh training driver."""
import os
import runpy
import receiver_cross_projection as cross_projection
import node_projection_model

mesh_install = node_projection_model.install

def install(output):
    mesh_install(output)
    cross_projection.install()

node_projection_model.install = install
runpy.run_module(os.environ['PROJECTION_DRIVER'], run_name='__main__')
