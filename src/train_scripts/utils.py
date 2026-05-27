# Functions taken from ikrlib.py from https://www.fit.vut.cz/study/course/SUR/public/prednasky/demos/
import numpy as np
from numpy.random import randn
from numpy.linalg import inv
from scipy.fftpack import dct
from scipy.special import logsumexp

# GMM-related functions
def logpdf_gauss(x, mu, cov):
    assert(mu.ndim == 1 and len(mu) == len(cov) and (cov.ndim == 1 or cov.shape[0] == cov.shape[1]))
    x = np.atleast_2d(x) - mu
    if cov.ndim == 1:
        return -0.5 * (len(mu)*np.log(2*np.pi) + np.sum(np.log(cov)) + np.sum((x**2)/cov, axis=1))
    else:
        return -0.5 * (len(mu)*np.log(2*np.pi) + np.linalg.slogdet(cov)[1] + np.sum(x.dot(inv(cov)) * x, axis=1))

def logpdf_gmm(x, ws, mus, covs):
    return logsumexp([np.log(w) + logpdf_gauss(x, m, c) for w, m, c in zip(ws, mus, covs)], axis=0)

def train_gmm(x, ws, mus, covs):
    gamma = np.vstack([np.log(w) + logpdf_gauss(x, m, c) for w, m, c in zip(ws, mus, covs)])
    logevidence = logsumexp(gamma, axis=0)
    gamma = np.exp(gamma - logevidence)
    tll = logevidence.sum()
    gammasum = gamma.sum(axis=1)
    ws = gammasum / len(x)
    mus = gamma.dot(x) / gammasum[:, np.newaxis]

    if covs[0].ndim == 1:  # diagonal covariance matrices
        covs = gamma.dot(x**2) / gammasum[:, np.newaxis] - mus**2
    else:
        covs = np.array([
            (gamma[i] * x.T).dot(x) / gammasum[i] - mus[i][:, np.newaxis].dot(mus[[i]])
            for i in range(len(ws))
        ])
    return ws, mus, covs, tll

# MFCC feature extraction
def mel(x):
    return 1127. * np.log(1. + x / 700.)

def mel_inv(x):
    return (np.exp(x/1127.) - 1.) * 700.

def mel_filter_bank(nfft, nbands, fs, fstart=0, fend=None):
    if not fend:
        fend = 0.5 * fs
    cbin = np.round(mel_inv(np.linspace(mel(fstart), mel(fend), nbands+2)) / fs * nfft).astype(int)
    mfb = np.zeros((int(nfft/2)+1, nbands))
    for ii in range(nbands):
        mfb[cbin[ii]:cbin[ii+1]+1, ii] = np.linspace(0., 1., cbin[ii+1]-cbin[ii]+1)
        mfb[cbin[ii+1]:cbin[ii+2]+1, ii] = np.linspace(1., 0., cbin[ii+2]-cbin[ii+1]+1)
    return mfb

def framing(a, window, shift=1):
    shape = (int((a.shape[0] - window) / shift) + 1, window) + a.shape[1:]
    strides = (a.strides[0] * shift, a.strides[0]) + a.strides[1:]
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)

def spectrogram(x, window, noverlap=None, nfft=None):
    if np.isscalar(window): window = np.hamming(window)
    if noverlap is None: noverlap = window.size // 2
    if nfft is None: nfft = window.size
    x = framing(x, window.size, window.size-noverlap)
    x = np.fft.fft(x*window, nfft)
    return x[:, :x.shape[1]//2+1]

def mfcc(s, window, noverlap, nfft, fs, nbanks, nceps):
    snrdb = 40
    noise = np.random.rand(s.shape[0])
    s = s + noise.dot(np.linalg.norm(s, 2)) / np.linalg.norm(noise, 2) / (10 ** (snrdb / 20))

    mfb = mel_filter_bank(nfft, nbanks, fs, 32)
    dct_mx = dct(np.eye(nbanks), norm='ortho')[:nceps]

    S = spectrogram(s, window, noverlap, nfft)
    return dct_mx.dot(np.log(mfb.T.dot(np.abs(S.T)))).T





