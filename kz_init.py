#!/usr/bin/env python3
"""
    kz_init.py
    Adriano Poci
    University of Oxford
    2026

    <adriano.poci@physics.ox.ac.uk>

    Platforms
    ---------
    Unix, Windows

    Synopsis
    --------
    Light Python wrapper defining per-galaxy properties.

    Author
    ------
    Adriano Poci <adriano.poci@physics.ox.ac.uk>


History
-------
v1.0:	Made universal `kz_init` for all galaxies. 22 July 2026
"""

def props(galaxy, **kwargs):
    if 'NGC4365' in galaxy:
        propDict = dict(galaxy='NGC4365', mPath='hdhdc4365', SN=100, nCuts=20,
            lOrder=1, specRange=[4700, 6250], full=True, lsf=True, iso='BaSTI',
            nProcs=1, band='F814W', runSwitch=None, kind='SMILES', cont=False,
            smask=[[4700, 4720], [5530, 5555], [6255, 6335], [7580, 7700],
                [8775, 9000]], warm='resume', cpu_processes=12, blas_threads=2,
            orbitWeights=True, sspIdx=(
                [-1.26, -0.96, -0.66, -0.35, -0.25, 0.06, 0.15, 0.26],
                [3.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 14.0],
                [-0.2, 0.0, 0.2, 0.4, 0.6]), runnerKwargs=dict(
                regularisation_scale=0.0, minimum_l2_at_zero=True,
                minimum_l2_rss_rtol=1e-6,
                spatial_mask = {'exclude_radius': 1.0}), **kwargs)
            # # old SSP
            # sspIdx=([-1.49, -0.96, -0.66, -0.3, 0.06, 0.15, 0.26],
            # [3.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            # [-0.2, 0.0, 0.2, 0.4, 0.6]), **kwargs)
    elif 'FCC170' in galaxy:
        propDict = dict(galaxy='FCC170', mPath='hd170', SN=100, nCuts=15,
            lOrder=1, specRange=[5100, 6650], full=True, lsf=True, iso='BaSTI',
            nProcs=1, band='r', runSwitch='fit', kind='SMILES', cont=True,
            smask=[[4700, 4720], [5530, 5555], [6255, 6335], [7580, 7700],
                [8775, 9000]], warm='resume', cpu_processes=8, blas_threads=2,
            orbitWeights=True, sspIdx=(
                [-1.26, -0.96, -0.66, -0.35, -0.25, 0.06, 0.15, 0.26],
                [3.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5, 14.0],
                [-0.2, 0.0, 0.2, 0.4, 0.6]), runnerKwargs=dict(
                regularisation_scale=0.0), **kwargs)
    else:
        raise ValueError(f"Unknown galaxy '{galaxy}'")
    
    return propDict