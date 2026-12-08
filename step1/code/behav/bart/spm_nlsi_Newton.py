#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
from scipy.sparse.linalg import inv
import sys
import os
import copy
from scipy.sparse import csr_matrix, csc_matrix, eye
from scipy.linalg import svd, cholesky, expm
from scipy.sparse.linalg import expm_multiply, svds
from scipy import sparse
import re
import types

def spm_nlsi_Newton(M, Y, U):
    # Extract options
    Nmax = 128

    # Convert log-likelihood function to a function handle
    L = M['L']

    # Initial parameters
    try:
        P = M['P']
        print('Parameter initialization successful')
    except:
        P = M['pE']

    # Prior moments (assume uninformative priors if not specified)
    pE = M['pE']
    try:
        pC = M['pC']
    except:
        num_p = len(M['pE'])
        pC = np.eye(num_p) * np.exp(16)

    # Unpack covariance
    if isinstance(pC, dict):
        pC = np.diag(pC['pC'])

    # Dimension reduction of parameter space
    V = np.linalg.svd(pC, 0)[0]    # (num_p, num_p)  ; 기존 코드에선 spm_svd 사용

    # Second-order moments (in reduced space)
    pC = V.T @ pC @ V
    pC = sparse.csr_matrix(pC)
    ipC = sparse.csr_matrix(inv(pC))

    # Initialize conditional density
    list(P.values())
    p = V.T @ (np.array(list(P.values())) - np.array(list(pE.values())))
    Ep = spm_unvec(np.diag(list(pE.values())) + V @ p, pE)
     
    # Variational Laplace
    criterion = [0, 0, 0, 0]
    C = {'F': -np.inf}  # Free energy
    v = -4  # Log ascent rate

    for k in range(1, Nmax + 1):
        # Log-likelihood f, gradients; dfdp and curvature dfdpp
        dfdpp, dfdp, f = spm_diff(L, Ep, M, Y, U, [1, 1], [V])
        dfdp = np.array(dfdp)
        dfdpp = np.array(dfdpp)
        # Ensure prior bounds on curvature
        D, E = np.linalg.eig(dfdpp)   # D.shape = (4,) : value, E.shape = (4,4) :vector
        dfdpp = sparse.csr_matrix(E @ np.diag(D * (D < 0)) @ E.T)   # (4, 4)
        # Conditional covariance
        Cp = inv(ipC - dfdpp)
        
        # Free energy: F(p) = log evidence - divergence
        C_tmp = ipC @ Cp
        F = f - np.dot(p.T, ipC @ p) / 2 + spm_logdet(C_tmp) / 2
        G = F
 
        # Record increases and reference log-evidence for reporting
        if k > 1:
            print(' actual:', F - C['F'])
        else:
            F0 = F

        # If F has increased, update gradients and curvatures for E-Step
        if F > C['F'] or k < 8:
            # Accept current estimates
            C['p'] = p
            C['F'] = F
            C['Cp'] = Cp

            # E-Step: Conditional update of gradients and curvature
            dFdp = dfdp - ipC @ p
            dFdpp = dfdpp - ipC

            # Decrease regularization
            v = min(v + 1 / 2, 4)
            str_ = 'EM:(+)'
        else:
            # Reset expansion point
            p = C['p']

            # Increase regularization
            v = min(v - 2, -4)
            str_ = 'EM:(-)'

        # E-Step: Update
        dp = spm_dx(dFdpp, dFdp, [v])  # <4x4>, (4,), -3.5
        p = p + dp   # p is (4,), so dp(result of spm_dx) should be (4,)
        Ep = spm_unvec(spm_vec(pE) + V @ p, pE)

        # Convergence
        dF = np.dot(dFdp.T, dp)
        print('%-6s: %i %6s %-6.3e %6s %.3e ' % (str_, k, 'F:', C['F'] - F0, 'dF predicted:', dF), end='')
        criterion = [dF < 1e-1] + criterion[:-1]
        if np.all(criterion):
            print('convergence')
            break

    # Outputs
    Ep = spm_unvec(spm_vec(pE) + V @ C['p'], pE)
    Cp = V @ C['Cp'] @ V.T
    F = C['F'] 

    return Ep, Cp, F


def spm_diff(*args):
    dx = np.exp(-8)

    # create inline object
    f = spm_funcheck(args[0])

    # parse input arguments
    if isinstance(args[-1], list):
        x = list(args[1:-2])
        n = args[-2]
        V = args[-1]
        q = 1
    elif isinstance(args[-1], int):
        x = list(args[1:-1])
        n = args[-1]
        V = [None] * len(x)
        q = 1
    elif isinstance(args[-1], str):
        x = list(args[1:-2])
        n = args[-2]
        V = [None] * len(x)
        q = 0
    else:
        raise ValueError('Improper call')
    
    # check transform matrices V = dxdy
    for i, xi in enumerate(x):
        if len(V) <= i:
            V.append(list())
            if i+1 in n:
                V[i] = speye(spm_length(xi))

    # initialise
    m = n[-1]
    xm = copy.deepcopy(spm_vec(x[(m - 1)]))
    J = []
    J = [None] * V[m-1].shape[1]

    # proceed to derivatives
    if len(n) == 1:
        # dfdx
        f0 = f(*x)   # 그냥 숫자가 나와야하는데 array가 나오는 문제 발생
        for i in range(len(J)):  # 각 파라미터에 대한 for문. 각 파라미터만 xm에서 dx씩 더해준 다음 dict로 변환해 리스트 xi의 첫번째 값으로 넣어주고 L을 계산하게 되는 것
            xi = copy.deepcopy(x)
            #xi[m - 1] = spm_unvec(xm + V[m - 1][:, i] * dx, xi[m - 1])
            xi[m - 1] = xm + V[m - 1][:, i] * dx
            f1 = f(*xi)
            J[i] = spm_dfdx(f1, f0, dx)

        # return numeric array for first-order derivatives
        f0 = spm_vec(f0)
        if xm is None:
            J = sparse(len(f0), 0)
        elif f0 is None:
            J = sparse(0, len(xm))

        if isinstance(f0, np.ndarray) and isinstance(J, list) and q:
            J = spm_dfdx_cat(J)

        return J, f0
    else:
        # dfdxdxdx....
        f0 = spm_diff(f, *x, n[:-1], V)
        p = True
        for i in range(len(J)):
            xi = copy.deepcopy(x)
            #xi[m - 1] = spm_unvec(xm + V[m - 1][:, i] * dx, xi[m - 1])
            xi[m - 1] = xm + V[m - 1][:, i] * dx
            fi = spm_diff(f, *xi, n[:-1], V)
            J[i] = spm_dfdx(fi[0], f0[0], dx)
            p = p & isinstance(J[i], np.ndarray)
        if p and q:
            #J = spm_dfdx_cat(J)
            J_tmp = np.zeros((J[0].shape[0], len(J)))
            for ii in range(len(J)):
                J_tmp[:,ii] = J[ii]
        return J_tmp, f0[0], f0[1]

def spm_dfdx(f, f0, dx):
    if isinstance(f, list):
        dfdx = f[:]
        for i in range(len(f)):
            dfdx[i] = spm_dfdx(f[i], f0[i], dx)
    elif isinstance(f, dict):
        dfdx = (spm_vec(f) - spm_vec(f0)) / dx
    else:
        dfdx = (f - f0) / dx
    return dfdx

def spm_dfdx_cat(J):
    if np.ndim(J[0]) == 1:
        J = spm_cat(J)
    else:
        J = spm_cat(np.transpose(J))
    return J

def spm_funcheck(f):
    # if f is already a function handle
    if callable(f) or f is None:
        return f
    
    # if f is filename or expression
    elif isinstance(f, str):
        if hasattr(np, f) or hasattr(np, f + '.py'):
            return getattr(np, f)
        else:
            # Here, you might want to implement additional checks for file existence
            # For simplicity, let's just attempt to evaluate it as an expression
            return lambda *args: eval(f)(*args)
    
    # if f is an inline object
    elif isinstance(f, interpolate.interp1d):
        args = ','.join(f.args)
        return eval(f'lambda {args}: {f}')
    


def spm_length(X):
    if isinstance(X, (int, float, complex, np.number, np.ndarray)):
        return np.prod(X.shape)
    
    # Vectorize logical arrays
    elif isinstance(X, np.ndarray) and X.dtype == np.bool:
        return np.prod(X.shape)
    
    # Vectorize structure into cell arrays
    elif isinstance(X, dict):
        n = 0
        for key in X.keys():
            for val in X[key]:
                n += spm_length(val)
        return n

    # Vectorize cells into numerical arrays
    elif isinstance(X, (list, tuple)):
        n = 0
        for item in X:
            n += spm_length(item)
        return n
    
    else:
        return 0

def spm_diag(*args):
    try:
        X = args[0]
    except IndexError:
        raise ValueError('Not enough input arguments.')

    # Use built-in np.diag for most data types
    if not isinstance(X, (list, tuple)):
        return np.diag(*args)

    # Or use the following for cell arrays
    else:
        try:
            K = args[1]
        except IndexError:
            K = 0

        m, n = len(X), len(X[0]) if X else 0

        # Return the cell array whose K-th diagonal is X
        if any([m, n] == 1):
            D = [None] * (max(m, n) + abs(K))
            D[np.diag(np.ones(max(m, n)), K).astype(bool)] = X

        # Return the K-th diagonal of X
        else:
            D = [X[i][j] for i, j in np.argwhere(np.diag(np.ones(max(m, n) - abs(K)), K))]

        return D

def spm_svd(X, U=1e-6):
    if U < 1e-6:
        U = 1e-6
    if U >= 1:
        U -= 1e-6
    if U <= 0:
        U = 64 * np.finfo(float).eps

    # Deal with sparse matrices
    p = np.any(X, axis=1).nonzero()[0]
    q = np.any(X, axis=0).nonzero()[0]
    X = X[p][:, q]

    # SVD
    if isinstance(X, csc_matrix):
        try:
            X = X.toarray()
        except:
            pass

    i, j, s = np.where(X)
    m, n = X.shape

    if np.any(i - j):
        # Off-leading diagonal elements - full SVD
        if m > n:
            v, S, v = svd(X.T @ X, full_matrices=False)
            S = np.diag(S)
            j = np.where(S @ len(S) / np.sum(S) > U)[0]
            v = v[:, j]
            u = spm_en(X @ v)
            S = np.sqrt(S[j, j])
        elif m < n:
            u, S, u = svd(X @ X.T, full_matrices=False)
            S = np.diag(S)
            j = np.where(S @ len(S) / np.sum(S) > U)[0]
            u = u[:, j]
            v = spm_en(X.T @ u)
            S = np.sqrt(S[j, j])
        else:
            u, S, v = svd(X, full_matrices=False)
            S = np.diag(S ** 2)
            j = np.where(S @ len(S) / np.sum(S) > U)[0]
            v = v[:, j]
            u = u[:, j]
            S = np.diag(S[j, j])
    else:
        S = csc_matrix((s, (range(len(i)), range(len(j)))), shape=(m, n))
        u = eye(m, n)
        v = eye(m, n)
        s = np.diag(S.toarray()) ** 2
        j = np.argsort(-s)
        S = S[j][:, j]
        v = v[:, j]
        u = u[:, j]
        s = np.diag(S.toarray()) ** 2
        j = np.where(s @ len(s) / np.sum(s) > U)[0]
        v = v[:, j]
        u = u[:, j]
        S = S[j][:, j]

    # Replace in full matrices
    j = len(j)
    M, N = X.shape
    U = csc_matrix((M, j))
    V = csc_matrix((N, j))
    if j:
        U[p] = u
        V[:, q] = v

    return U, S, V

def spm_en(X):
    # Implement spm_en function if it's a custom function
    pass

def spm_vec(*args):
    if len(args) > 1:
        args = [args[0]] + list(args[1:])

    X = args[0]

    # Vectorize numerical arrays
    if isinstance(X, (int, float, complex, np.number, np.ndarray)):
        return X.flatten() # np.diag(X) 

    # Vectorize logical arrays
    elif isinstance(X, np.ndarray) and X.dtype == np.bool:
        return X.flatten()

    # Vectorize structure into cell arrays
    elif isinstance(X, dict):
        vX = []
        for val in X.values():
            vX.append(val)
        return np.array(vX)

    # Vectorize cells into numerical arrays
    elif isinstance(X, (list, tuple)):
        vX = []
        for item in X:
            vX.extend(spm_vec(item))
        return vX

    else:
        return []

def spm_unvec(vX, *args):
    if len(args) > 1:
        return spm_unvec(vX, *args)
    
    if len(args) == 1:
        X = args[0]
    else:
        X = args

    # Check if vX is numeric
    if not (isinstance(vX, (int, float, complex, np.number, np.ndarray)) or isinstance(vX, np.bool_)):
        vX = spm_vec(vX)

    # Reshape numerical arrays
    if isinstance(X, (int, float, complex, np.number, np.ndarray)) or isinstance(X, np.bool_):
        if np.ndim(X) > 2:
            X[:] = vX[:X.size].reshape(X.shape)
        else:
            X[:] = vX[:X.size].reshape(X.shape)
        return X

    # Fill in structure arrays
    elif isinstance(X, dict):
        i = 0
        for key, val in X.items():
            if np.ndim(vX) > 1:
                X[key] = vX[i, i]
            elif np.ndim(vX) == 1:
                X[key] = vX[i]
            i = i + 1
        return X

    # Fill in cell arrays
    elif isinstance(X, (list, tuple)):
        for i, item in enumerate(X):
            if isinstance(item, (int, float, complex, np.number, np.ndarray)) or isinstance(item, np.bool_):
                n = item.size
            else:
                n = spm_length(item)
            X[i] = spm_unvec(vX[:n], item)
            vX = vX[n:]
        return X

    else:
        X = []
        return X

def spm_logdet(C):
    try:
        C = C.toarray()
    except:
        pass
    if C.ndim == 1:
        if C[0] != 0:
            tmp_idx = [[0, 0]]
            s = [C]
        else:
            return np.nan           
    else:
        i = [x for x in range(C.shape[0]) if C[x, x] != 0]
        C = C[i,:][:, i]
        tmp_idx = [[i,j] for i in range(C.shape[0]) for j in range(C.shape[0]) if C[i, j] != 0]
        s = [C[tmp_idx[i][0],tmp_idx[i][1]] for i in range(len(tmp_idx))]
        if len(i) == 0:
            return np.nan

    # Tolerance value
    TOL = 1e-16
    
    s = np.array(s)
    
    if len(tmp_idx) > C.shape[0]:
        # Asymmetric matrix  ; generally C is symmetric so that C-C.T is 0
        if np.linalg.norm(C - C.T, np.inf) > TOL:
            try:
                s, v_tmp = svd(C, compute_uv=False)
            except:
                u_tmp, s, v_tmp = svd(C)
        else:
            # Non-diagonal sparse matrix
            try:
                R = cholesky(C, lower=True)
                H = 2 * np.sum(np.log(np.diag(R)))
            except:
                try:
                    s, v_tmp = svd(C, compute_uv=False)
                except:
                    u_tmp, s, v_tmp = svd(C)
    # If still here, singular values in s (diagonal values as a special case)
    H = np.sum(np.log(s[(s > TOL) & (s < 1 / TOL)]))

    return H

def spm_cat(x, d=None):
    if not isinstance(x, list):
        return x

    # Concatenation over a specific dimension
    if d is not None:
        n, m = len(x), len(x[0])

        # Concatenate over the first dimension
        if d == 1:
            y = [spm_cat([row[i]]) for i in range(m)]

        # Concatenate over the second dimension
        elif d == 2:
            y = [spm_cat([row[i] for row in x]) for i in range(n)]

        # Only viable for 2-D arrays
        else:
            raise ValueError('Unknown option')

        x = y
        return x

    # Find dimensions to fill in empty partitions
    I = np.zeros((len(x), len(x[0])), dtype=int)
    J = np.zeros((len(x), len(x[0])), dtype=int)

    for i, row in enumerate(x):
        for j, item in enumerate(row):
            if isinstance(item, list):
                x[i][j] = spm_cat(item)
            u, v = np.shape(item)
            I[i, j] = u
            J[i, j] = v

    I = np.max(I, axis=1)
    J = np.max(J, axis=0)

    # Sparse and empty partitions
    for i, row in enumerate(x):
        for j, item in enumerate(row):
            if not item:
                x[i][j] = csr_matrix((I[i], J[j]))

    # Concatenate
    y = []
    for row in x:
        y.append(np.concatenate(row, axis=1))

    try:
        x = csr_matrix(np.concatenate(y, axis=0))
    except ValueError:
        x = np.concatenate(y, axis=0)

    return x

def spm_funcheck(f):
    # if f is already a function handle
    if isinstance(f, types.FunctionType) or f is None:
        h = f
    
    # if f is filename or expression
    elif isinstance(f, str):
        if callable(f) or hasattr(np, f):
            h = eval(f)
        else:
            h = spm_funcheck(compile(f, '', 'eval'))
    
    # if f is an inline object
    elif isinstance(f, types.CodeType):
        # Get the arguments from the function code object
        args = re.findall(r'\(.*?\)', f.co_varnames)[0]
        args = args[1:-1]  # Remove parentheses
        args = args.split(', ')
        # Define a lambda function using the function code and arguments
        h = lambda *args: eval(f, globals(), dict(zip(f.co_varnames, args)))
    
    return h


def spm_dx(dfdx, f, t=None):
    # dfdx = <pxp>
    # f = (p,)
    # t = [float]  ; list of len = 1
    nmax = 512
    if t is None:
        t = np.inf
    
    xf = f
    f = spm_vec(f)
    n = len(f)

    # Regularizer for t
    if isinstance(t, list) or isinstance(t, np.ndarray):
        if isinstance(t, list):
            t = t[0]
        if np.isscalar(t):
            t = np.exp(t - spm_logdet(dfdx) / n) # 기존 코드에선 spm_logdet 사용
        else:
            t = np.exp(t - np.log(np.diag(-dfdx)))

    # Use pseudo-inverse if all t > TOL
    if np.min(t) > np.exp(16):
        dx = -spm_pinv(dfdx) @ f  # 기존 코드에선 (3x3)*(3x1) -> (3,1)
                                  # 여기선 (3x3)*(3,) -> (3,)
    else:
        if np.isscalar(t):
            t = np.diag([t])  # 실수인 t를 (1,1) array로

        # Augment Jacobian and take matrix exponential
        J = np.block([[np.zeros((1, 1)), np.zeros((1, dfdx.shape[0]))],
                      [t * f.reshape(-1, 1), t * dfdx.toarray()]])    #(5, 5)
        
        if n <= nmax:
            dx = expm(J)[:, 0] # 기존 코드에선 spm_expm 사용  , (5,)
        else:
            print('이걸 하네?')
            x = np.zeros(n + 1)
            x[0] = 1
            dx = expv(J, x)[:, 1:]
        dx = dx[1:]
    dx = np.real(dx)
    return dx

def expv(t, A, v, tol=1.0e-7, m=30):
    """
    Computes an approximation of w = exp(t*A)*v using Krylov subspace projection techniques.
    
    n, _ = A.shape
    if m is None:
        m = min(n, 30)

    anorm = np.linalg.norm(A, np.inf)
    mxrej = 10
    btol = 1.0e-7
    gamma = 0.9
    delta = 1.2
    mb = m
    t_out = abs(t)
    nstep = 0
    t_new = 0
    t_now = 0
    s_error = 0
    rndoff = anorm * np.finfo(float).eps

    k1 = 2
    xm = 1 / m
    normv = np.linalg.norm(v)
    beta = normv
    fact = (((m + 1) / np.exp(1)) ** (m + 1)) * np.sqrt(2 * np.pi * (m + 1))
    t_new = (1 / anorm) * ((fact * tol) / (4 * beta * anorm)) ** xm
    s = 10 ** (np.floor(np.log10(t_new)) - 1)
    t_new = np.ceil(t_new / s) * s
    sgn = np.sign(t)
    nstep = 0

    w = v
    hump = normv
    while t_now < t_out:
        nstep += 1
        t_step = min(t_out - t_now, t_new)
        V = np.zeros((n, m + 1))
        H = np.zeros((m + 2, m + 2))

        V[:, 0] = (1 / beta) * w.flatten()
        for j in range(m):
            p = A @ V[:, j]
            for i in range(j):
                H[i, j] = V[:, i] @ p
                p = p - H[i, j] * V[:, i]
            s = np.linalg.norm(p)
            if s < btol:
                k1 = 0
                mb = j
                t_step = t_out - t_now
                break
            H[j + 1, j] = s
            V[:, j + 1] = (1 / s) * p
        if k1 != 0:
            H[m + 2, m + 1] = 1
            avnorm = np.linalg.norm(A @ V[:, m + 1])
        ireject = 0
        while ireject <= mxrej:
            mx = mb + k1
            F = expm(sgn * t_step * H[:mx, :mx])
            if k1 == 0:
                err_loc = btol
                break
            else:
                phi1 = np.abs(beta * F[m + 1, 0])
                phi2 = np.abs(beta * F[m + 2, 0] * avnorm)
                if phi1 > 10 * phi2:
                    err_loc = phi2
                    xm = 1 / m
                elif phi1 > phi2:
                    err_loc = (phi1 * phi2) / (phi1 - phi2)
                    xm = 1 / m
                else:
                    err_loc = phi1
                    xm = 1 / (m - 1)
            if err_loc <= delta * t_step * tol:
                break
            else:
                t_step = gamma * t_step * (t_step * tol / err_loc) ** xm
                s = 10 ** (np.floor(np.log10(t_step)) - 1)
                t_step = np.ceil(t_step / s) * s
                if ireject == mxrej:
                    raise ValueError("The requested tolerance is too high.")
                ireject += 1
        mx = mb + max(0, k1 - 1)
        w = V[:, :mx] @ (beta * F[:mx, 0])
        beta = np.linalg.norm(w)
        hump = max(hump, beta)

        t_now += t_step
        t_new = gamma * t_step * (t_step * tol / err_loc) ** xm
        s = 10 ** (np.floor(np.log10(t_new)) - 1)
        t_new = np.ceil(t_new / s) * s

        err_loc = max(err_loc, rndoff)
        s_error += err_loc
    err = s_error
    hump = hump / normv

    return w, err, hump
    """
    pass
  
def padm(A, p=6):
    """
    Computes the matrix exponential exp(A) using the irreducible (p,p)-degree rational Pade approximation.
    """
    n, _ = A.shape

    # Pade coefficients
    c = np.ones(p + 1)
    for k in range(1, p + 1):
        c[k] = c[k - 1] * ((p + 1 - k) / (k * (2 * p + 1 - k)))

    # Scaling
    s = np.linalg.norm(A, np.inf)
    if s > 0.5:
        s = max(0, int(np.fix(np.log(s) / np.log(2))) + 2)
        A = 2 ** (-s) * A

    # Horner evaluation of the irreducible fraction
    I = np.eye(n)
    A2 = A @ A
    Q = c[p] * I
    P = c[p - 1] * I
    odd = 1
    for k in range(p - 2, -1, -1):
        if odd == 1:
            Q = Q @ A2 + c[k] * I
        else:
            P = P @ A2 + c[k] * I
        odd = 1 - odd

    if odd == 1:
        Q = Q @ A
        Q = Q - P
        E = -(I + 2 * (Q @ np.linalg.solve(P, Q)))
    else:
        P = P @ A
        Q = Q - P
        E = I + 2 * (Q @ np.linalg.solve(P, Q))

    # Squaring
    for _ in range(s):
        E = E @ E

    return E

def spm_pinv(A, TOL=None):
    m, n = A.shape
    if A.size == 0:  # size는 요소 개수 반환
        return np.zeros((n, m))

    # Try generalized inverse
    if TOL is None:
        try:
            X = np.linalg.inv(A.T @ A) @ A.T
            if np.all(np.isfinite(X)):
                return X
        except np.linalg.LinAlgError:
            pass

    # Pseudo-inverse
    U, S, Vt = svds(A, k=min(m, n) - 1)
    S = np.diag(S)

    if TOL is None:
        TOL = max(m, n) * np.finfo(float).eps

    r = np.sum(np.abs(S) > TOL)
    if r == 0:
        X = np.zeros((n, m))
    else:
        i = np.arange(r)
        S = np.diag(1 / S[i, i])
        X = Vt[i, :].T @ S @ U[:, i].T

    return X
