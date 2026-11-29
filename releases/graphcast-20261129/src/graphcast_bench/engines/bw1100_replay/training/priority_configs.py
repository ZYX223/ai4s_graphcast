"""Candidate layouts for the three gradient products selected from the h1 trace."""
from edge_configs import Config, DW
from plans import descriptors

EDGE_DX, EDGE_DW = descriptors(1618746, 512, 512)
GROUPS = {'p0': [('dx', EDGE_DX), ('dw', EDGE_DW)], 'p1': [('dw', DW)]}


def sweep(product):
    if product == EDGE_DX:
        return [Config('priority_dx_b{}_pack{}'.format(bk, int(pack)),128,128,bk,8,1,True,True,pack)
                for bk in (32,64) for pack in (False,True)]
    if product not in (EDGE_DW, DW):
        raise ValueError(product)
    label = 'p0' if product==EDGE_DW else 'p1'
    tiles = [(32,8),(32,1)] if product==EDGE_DW else [(32,1),(64,8)]
    return [Config('priority_{}_b{}_g{}_s{}'.format(label,bk,group,parts),
                   128,128,bk,group,parts,True,True,False)
            for bk,group in tiles for parts in (64,128)]


def control(product, previous):
    choice=previous.get(product.tag,'old')
    return product.tag if choice=='old' else choice


def merge_selection(previous, winners):
    chosen=dict(previous)
    chosen.update({k:v for k,v in winners.items() if v!='old'})
    return chosen
