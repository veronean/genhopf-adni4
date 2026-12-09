# v2 (work in progress, not part of the article)

Cortical + subcortical parcellation: Schaefer-200 + Tian S1 (216 nodes).

- `subcortex_cells.py`: cells for the parcellation notebook. S1 builds the combined atlas (Schaefer labels 1-200 unchanged, Tian S1 as 201-216); S2 builds the 216-node SC (cortex: the HCP count matrix of v1; subcortex: ENIGMA Toolbox HCP SC mapped onto Tian S1, or fully connected); S3 checks the subcortical signal before fitting (coverage, split-half FC reliability, voxel-mode capture), with decision rules fixed in advance.
- `subcortex_notebook_edits.py`: the `PARC` flag for the step-3, parcel-LEiDA and step-4 notebooks (outputs in `*_s216/`; lambda and k kept from v1).

Needs the Tian S1 atlas (FSL/MNI152NLin6Asym version, github.com/yetianmed/subcortex) and the ENIGMA Toolbox (github.com/MICA-MNI/ENIGMA) in the paths set at the top of the cells.
