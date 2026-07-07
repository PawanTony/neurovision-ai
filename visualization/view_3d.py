import pyvista as pv

def visualize(mask):
    grid = pv.wrap(mask)

    plotter = pv.Plotter()
    plotter.add_volume(grid, opacity="linear")
    plotter.show()