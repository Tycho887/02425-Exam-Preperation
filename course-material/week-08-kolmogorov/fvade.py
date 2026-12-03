import numpy as np

def fvade(u, D, xgrid, bc):

    '''
    FVADE Discretize advection-diffusion equation using finite volume

   G=fvade(u,D,xgrid,bc) discretizes the advection-diffusion
   equation dC/dt = -(u*C-D*C')' on an interval [a,b] using the finite-volume method.
    :param u: lambda function for advection
    :param D: lambda function for diffusion
    :param xgrid: Array containing positions of cell interfaces
    :param bc: String code for type of boundary condition:
             'r': Reflecting boundaries
             'p': Periodic boundaries
             'a': Absorbing boundaries
             'e': Return generator, Extended to include absorbing boundaries
    :return: G (matrix). The generator of the approximating discrete-time Markov chain.
            Note: G operates on probabilities (not densities,
            in case of non-uniform grids) by multiplication from the left.

Example:
D = lambda x: 0.5*1**2*x
u = lambda x: 0.5*(2 - x) - 0.5*1**2
xgrid = np.linspace(0,2,100)
G = fvade(u,D,xgrid,'r')
    '''


    # Make xgrid an array if it is a list
    if type(xgrid) is list:
        xgrid = np.asarray(xgrid)

    # Number of grid cells
    nc = len(xgrid) - 1
    dx = np.diff(xgrid)

    # Indices of left and right cell with wrap around
    Ileft = [nc-1] + list(np.linspace(0, nc-2, int(nc-1)))
    Iright = list(np.linspace(1, nc-1, int(nc-1))) + [0]

    # Diffusivities at left interfaces
    Dil = D(xgrid[0:nc])
    Dir = D(xgrid[1:(nc+1)])

    # Diffusion elements of the generator
    Dl = 2*Dil/dx/(dx + dx[np.array(Ileft).astype(int)])
    Dr = 2*Dir/dx/(dx + dx[np.array(Iright).astype(int)])

    # Advection at left and right interfaces
    Uil = u(xgrid[0:nc])
    Uir = u(xgrid[1:(nc+1)])

    # Advection elements of the generator
    temp_Uil = -1*Uil
    temp_Uil[(temp_Uil - np.absolute(temp_Uil) * 0.9999) <= 0] = 0
    Ul = temp_Uil/dx
    temp_Uir = 1*Uir
    temp_Uir[(temp_Uir - np.absolute(temp_Uir) * 0.9999) <= 0] = 0
    Ur = temp_Uir/dx

    # Extended generator
    Ge = np.diag(np.append(Dl+Ul, [0]), -1) + np.diag(np.append([0], Dr+Ur), 1)

    # Handle boundary conditions
    if bc == 'p':
        G = Ge[1:(nc+1), 1:(nc+1)]
        G[0, nc-1] = Ge[1, 0]
        G[nc-1, 0] = Ge[nc-2, nc-1]
        G = G - np.diag(np.sum(G, axis=1))

    elif bc == 'r':
        G = Ge[1:(nc+1), 1:(nc+1)]
        G = G - np.diag(np.sum(G, axis=1))

    elif bc == 'a':
        Ge = Ge - np.diag(np.sum(Ge, axis=1))

        G = Ge[1:(nc+1), 1:(nc+1)]

    elif bc == 'e':
        Ge = Ge - np.diag(np.sum(Ge, axis=1))
        G = Ge

    else:
        raise("Error: Unknown boundary condtion.")

    return G
'''
D = lambda x: 0.5*1**2*x
u = lambda x: 0.5*(2 - x) - 0.5*1**2

xgrid = np.linspace(0,2,100)

G = fvade(u,D,xgrid,'r')
'''
