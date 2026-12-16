# QTLAB2627 Qubit1 Group
Laboratory of Quantum Technologies, Materials and Sensors  
Laboratory class for the Master's degree in Physic at the University of Milano-Bicocca.


Updating the Local Package (qtlab)

Using pip (in your active .venv): Run pip install -e . once—any subsequent edits inside src/qtlab/ apply automatically without reinstalling (only re-run pip install -r requirements.txt if dependencies change).

Using uv: Run uv sync after pulling changes to update your environment and link the local qtlab package in editable mode.

Refreshing in Jupyter Notebooks: Add %load_ext autoreload and %autoreload 2 in your first notebook cell so edits to src/qtlab/ reload automatically without restarting the kernel.