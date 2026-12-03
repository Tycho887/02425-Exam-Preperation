function G=fvade(u,D,xgrid,bc)
% FVADE Discretize advection-diffusion equation using finite volume
%
%   G=fvade(u,D,xgrid,bc) discretizes the advection-diffusion 
%   equation 
% 
%      dC/dt = -(u*C-D*C')' 
%
%   on an interval [a,b] using the finite-volume method.
%
% Input:
%   u,D :  Function handles for advection and diffusion
%   xgrid: A vector containing positions of cell interfaces
%   bc:    Single character code for boundary conditions
%          'r': Reflecting boundaries
%          'p': Periodic boundaries
%          'a': Absorbing boundaries
%          'e': Return generator, Extended to include absorbing boundaries
%
% Output:
%   G:     The generator of the approximating discrete-time
%          Markov chain. Note: G operates on probabilities 
%          (not densities, in case of non-uniform grids)
%          by multiplication from the left.
%
% Example: To find the invariant density when advection and 
% diffusion are constant =1, on interval [0,1] with uniform grid
% size 0.01 and reflecting boundaries:
%
%   G = fvade(@(x)1,@(x)1,0:0.01:1,'r');
%   mu = null(G')';
%   mu = mu/sum(mu);
%   mu = mu/0.01;


% Number of grid cells
nc = length(xgrid)-1;
dx = diff(xgrid);

% Indeces of left and right cell, with wrap around
Ileft = [nc,1:(nc-1)];
Iright= [2:nc,1];

% Diffusivities at left interfaces
Dil = D(xgrid(1:nc));
Dir = D(xgrid(2:(nc+1)));

% Diffusion elements of the generator
Dl = 2*Dil./dx./(dx + dx(Ileft));
Dr = 2*Dir./dx./(dx + dx(Iright));

% Advection at left and right interfaces
Uil = u(xgrid(1:nc));
Uir = u(xgrid(2:(nc+1)));

% Advection elements of the generator
Ul = max(-Uil,0)./dx;
Ur = max( Uir,0)./dx;

% Extended generator
Ge = diag([Dl+Ul,0],-1) + diag([0,Dr+Ur],1);

% Handle boundary conditions

if bc(1)=='p',
  G = Ge(2:(nc+1),2:(nc+1));
  G(1,nc) = Ge(2,1);
  G(nc,1) = Ge(nc-1,nc);
  
  G = G - diag(sum(G,2));
end

if bc(1)=='r',
  G = Ge(2:(nc+1),2:(nc+1));
  
  G = G - diag(sum(G,2));
end

if bc(1)=='a',
  Ge = Ge - diag(sum(Ge,2));

  G = Ge(2:(nc+1),2:(nc+1));
end

if bc(1)=='e',
  Ge = Ge - diag(sum(Ge,2));
  G = Ge;
end


