# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 12:27:14 2026

@author: kgasser
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial.distance import pdist, squareform

class SpatialGrid:
    def __init__(self, cluster_da, cluster_id, crs_target=3035):
        self.cluster_da = cluster_da
        self.cluster_id = cluster_id
        self.crs_target = crs_target
        
        # Internal caches
        self._cluster_box = None
        self._grid_structure = None
        self._coords_projected = None
        self._membership_mask = None
        self._distance_matrix = None
        
    @property
    def cluster_box(self):
        if self._cluster_box is None:
            cluster_box = self.cluster_da.where(self.cluster_da == self.cluster_id, drop=True)
            
            # Restore multi-index if missing
            if not isinstance(cluster_box.indexes.get('gridcell'), pd.MultiIndex):
                cluster_box = cluster_box.set_index(gridcell=['lat', 'lon'])
            self._cluster_box = cluster_box
        return self._cluster_box
    
    @property
    def grid_structure(self):
        if self._grid_structure is None:
            self._grid_structure = self.cluster_box.unstack('gridcell')
        return self._grid_structure
    
    @property
    def membership_mask(self):
        if self._membership_mask is None:
            self._membership_mask = ~np.isnan(self.grid_structure.values)
        return self._membership_mask
    
    @property
    def coords_projected(self):
        if self._coords_projected is None:
            cluster_box = self.cluster_box
    
            # 1. Unique sorted coordinates
            unique_lats = np.sort(np.unique(cluster_box.lat.values))
            unique_lons = np.sort(np.unique(cluster_box.lon.values))
    
            # 2. Unstack and reindex to force full grid
            grid_structure = cluster_box.unstack('gridcell')
            grid_structure = grid_structure.reindex(lat=unique_lats, lon=unique_lons)
    
            # 3. Create meshgrid
            grid_lat, grid_lon = np.meshgrid(unique_lats, unique_lons, indexing='ij')
    
            # 4. Project coordinates
            gdf_grid = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(grid_lon.flatten(), grid_lat.flatten()),
                crs="EPSG:4326"
            ).to_crs(epsg=self.crs_target)
    
            self._coords_projected = np.vstack([
                gdf_grid.geometry.x.values / 1000,
                gdf_grid.geometry.y.values / 1000
            ]).T
    
        return self._coords_projected

    @property
    def lats(self):
        """Return unique sorted latitudes of the grid."""
        return np.sort(np.unique(self.cluster_box.lat.values))

    @property
    def lons(self):
        """Return unique sorted longitudes of the grid."""
        return np.sort(np.unique(self.cluster_box.lon.values))


    
    @property
    def distance_matrix(self):
        if self._distance_matrix is None:
            from scipy.spatial.distance import pdist, squareform
            coords = self.coords_projected[self.membership_mask.ravel()]
            self._distance_matrix = squareform(pdist(coords))
        return self._distance_matrix
    
    def distance_matrix_anisotropic(self, aniso_ratio=1.0, aniso_angle=0.0):
     """
     Anisotropic distance matrix among active cells.

     aniso_ratio : float
         Stretch factor (>0). 1.0 = isotropic.
         If >1, distances in the 'minor' axis become effectively larger/smaller depending on convention.
     aniso_angle : float
         Rotation angle in radians (counter-clockwise).
     """
     coords_full = self.coords_projected  # (n_lat*n_lon, 2) in km
     coords_active = coords_full[self.membership_mask.ravel()]  # (n_active, 2)

     # Center for numerical stability
     X = coords_active - coords_active.mean(axis=0, keepdims=True)

     # Rotation matrix
     c, s = np.cos(aniso_angle), np.sin(aniso_angle)
     R = np.array([[c, -s],
                   [s,  c]])

     # Scaling (anisotropy)
     # Convention: scale y-axis by aniso_ratio (you can swap axes if you prefer)
     S = np.diag([1.0, float(aniso_ratio)])

     # Apply transform: first rotate then scale (or scale then rotate; pick one and stick to it)
     X_eff = X @ (S @ R).T

     return squareform(pdist(X_eff))
