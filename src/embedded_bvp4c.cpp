#include "ode_internal.hpp"

#include <keel/ref.h>
#include <numkit/sys/plugin.hpp>

namespace numkit::ode::detail {

namespace {

const char *kBvp4cMSource = R"NKM(
function solinit = bvpinit(x, yinit, params)
  xv = x(:)';
  m = numel(xv);
  if ischar(yinit) || isstring(yinit), yinit = str2func(yinit); end
  if isa(yinit, 'function_handle')
    if nargin >= 3 && ~isempty(params)
      y0 = yinit(xv(1), params);
    else
      y0 = yinit(xv(1));
    end
    y0 = y0(:);
    d = numel(y0);
    Y = zeros(d, m);
    Y(:, 1) = y0;
    for k = 2:m
      if nargin >= 3 && ~isempty(params)
        yk = yinit(xv(k), params);
      else
        yk = yinit(xv(k));
      end
      Y(:, k) = yk(:);
    end
  elseif ismatrix(yinit) && size(yinit, 2) == m && size(yinit, 1) >= 1 && numel(yinit) > m
    Y = yinit;
  else
    y0 = yinit(:);
    Y = y0 * ones(1, m);
  end
  solinit = struct();
  solinit.x = xv;
  solinit.y = Y;
  solinit.solver = 'bvpinit';
  if nargin >= 3 && ~isempty(params)
    solinit.parameters = params(:);
  end
end

function opts = bvpset(varargin)
  opts = odeset(varargin{:});
end

function val = bvpget(varargin)
  val = odeget(varargin{:});
end

function sol = bvp4c(odefun, bcfun, solinit, opts, varargin)
  if ischar(odefun) || isstring(odefun), odefun = str2func(odefun); end
  if ischar(bcfun)  || isstring(bcfun),  bcfun  = str2func(bcfun);  end
  if nargin < 4, opts = []; end
  rel_tol = 1e-3; abs_tol = 1e-6;
  if isstruct(opts)
    if isfield(opts, 'RelTol') && ~isempty(opts.RelTol), rel_tol = opts.RelTol; end
    if isfield(opts, 'AbsTol') && ~isempty(opts.AbsTol), abs_tol = min(opts.AbsTol(:)); end
  end
  X = solinit.x(:)';
  Y = solinit.y;
  has_params = isfield(solinit, 'parameters') && ~isempty(solinit.parameters);
  if has_params
    P = solinit.parameters(:);
    np = numel(P);
  else
    P = [];
    np = 0;
  end
  [d, N] = size(Y);
  % Ensure a reasonable mesh density for Lobatto IIIA 4th-order collocation.
  if N < 10
    Xnew = linspace(X(1), X(end), 25);
    Ynew = zeros(d, numel(Xnew));
    for r = 1:d
      Ynew(r, :) = interp1(X, Y(r, :), Xnew, 'linear');
    end
    X = Xnew; Y = Ynew; N = numel(X);
  end
  ntot = d * N + np;
  z = [Y(:); P];
  tol = max(1e-13, min(abs_tol, rel_tol) * 1e-6);
  r = NUMKIT_bvp4c_res(odefun, bcfun, X, z, d, N, np, has_params, varargin{:});
  rnrm = norm(r);
  for iter = 1:40
    if rnrm <= tol, break; end
    J = zeros(ntot, ntot);
    for j = 1:ntot
      h = max(1e-8, 1e-8 * abs(z(j)));
      zt = z; zt(j) = z(j) + h;
      rt = NUMKIT_bvp4c_res(odefun, bcfun, X, zt, d, N, np, has_params, varargin{:});
      J(:, j) = (rt - r) / h;
    end
    dz = -(J \ r);
    if any(isnan(dz)) || any(isinf(dz)), break; end
    alpha = 1.0;
    improved = false;
    for bt = 1:15
      zn = z + alpha * dz;
      rn = NUMKIT_bvp4c_res(odefun, bcfun, X, zn, d, N, np, has_params, varargin{:});
      nn = norm(rn);
      if isfinite(nn) && nn < rnrm
        z = zn; r = rn; rnrm = nn;
        improved = true;
        break;
      end
      alpha = 0.5 * alpha;
    end
    if ~improved || norm(alpha * dz) <= 1e-12 * (1 + norm(z))
      break;
    end
  end
  Y = reshape(z(1:d*N), d, N);
  if has_params, P = z(d*N+1:ntot); end
  YP = zeros(d, N);
  for k = 1:N
    if has_params
      fk = odefun(X(k), Y(:, k), P, varargin{:});
    else
      fk = odefun(X(k), Y(:, k), varargin{:});
    end
    YP(:, k) = fk(:);
  end
  sol = struct();
  sol.solver = 'bvp4c';
  sol.x = X;
  sol.y = Y;
  sol.yp = YP;
  if has_params, sol.parameters = P; end
end

function r = NUMKIT_bvp4c_res(odefun, bcfun, X, z, d, N, np, has_params, varargin)
  Y = reshape(z(1:d*N), d, N);
  if has_params, P = z(d*N+1:d*N+np); end
  F = zeros(d, N);
  for k = 1:N
    if has_params
      fk = odefun(X(k), Y(:, k), P, varargin{:});
    else
      fk = odefun(X(k), Y(:, k), varargin{:});
    end
    F(:, k) = fk(:);
  end
  if has_params
    rbc = bcfun(Y(:, 1), Y(:, N), P, varargin{:});
  else
    rbc = bcfun(Y(:, 1), Y(:, N), varargin{:});
  end
  r = zeros(d * N + np, 1);
  r(1:d+np) = rbc(:);
  off = d + np;
  for k = 1:N-1
    h = X(k+1) - X(k);
    xm = 0.5 * (X(k) + X(k+1));
    ym = 0.5 * (Y(:, k) + Y(:, k+1)) - (h / 8.0) * (F(:, k+1) - F(:, k));
    if has_params
      fm = odefun(xm, ym, P, varargin{:});
    else
      fm = odefun(xm, ym, varargin{:});
    end
    fm = fm(:);
    r(off + (k-1)*d + 1 : off + k*d) = Y(:, k+1) - Y(:, k) - (h / 6.0) * (F(:, k) + 4.0 * fm + F(:, k+1));
  end
end

function sol = bvp5c(odefun, bcfun, solinit, opts, varargin)
  if nargin < 4, opts = []; end
  sol = bvp4c(odefun, bcfun, solinit, opts, varargin{:});
  sol.solver = 'bvp5c';
end
)NKM";

} // namespace

void registerEmbeddedBvp4c(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kBvp4cMSource));
}

} // namespace numkit::ode::detail
