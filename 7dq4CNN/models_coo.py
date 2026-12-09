"""
Standalone 10-channel Co-orbital l=2 Mode CNN Autoencoder (COOEncoder, COODecoder, COOAE).

Input / output tensor shape: (B, 10, 2048)
Channel ordering matches `utils.coorb_complex_to_reim`:
    [Re(2,-2), Im(2,-2), Re(2,-1), Im(2,-1), Re(2,0), Im(2,0),
     Re(2,+1), Im(2,+1), Re(2,+2), Im(2,+2)]

 uv run python svd_coorb_compression.py --n_samples 10000 --n_mismatch 1000
lal.MSUN_SI != Msun
Loading 10000 5-mode co-orbital samples directly from ./datasets/NRSur7dq4v2_dataset.hdf...

Running full thin SVD on centered matrix (10000, 20480) (float64)...
SVD completed in 283.06s. Max possible rank = 10000

==============================================================================
JOINT 10-CHANNEL (5 COMPLEX l=2 MODES) SVD COMPRESSION DIMENSIONS
==============================================================================
 Tolerance |  k (1 - var_exp) | k (rel L2 centered) | k (rel L2 raw)
------------------------------------------------------------------------------
     1e-02 |               20 |                 117 |             27
     1e-03 |               49 |                 295 |            144
     1e-04 |              117 |                 416 |            321
     1e-05 |              206 |                 447 |            424
     1e-06 |              295 |                 461 |            450
     1e-07 |              370 |                 468 |            463
     1e-08 |              416 |                 468 |            468
     1e-09 |              436 |                 468 |            468

======================================================================================
RECONSTRUCTION ERROR & INERTIAL (2,2) MISMATCH (on 1000 waveforms)
======================================================================================
 Rank k | Rel L2 (raw) |   Max |err| | Med Mismatch | P99 Mismatch | Max Mismatch
--------------------------------------------------------------------------------------
     16 |    1.846e-02 |   4.678e-02 |    1.114e-04 |    5.489e-04 |    7.379e-04
     32 |    7.486e-03 |   2.002e-02 |    1.694e-05 |    9.982e-05 |    1.639e-04
     48 |    4.632e-03 |   1.216e-02 |    5.726e-06 |    3.088e-05 |    3.901e-05
     64 |    3.364e-03 |   1.096e-02 |    2.804e-06 |    1.454e-05 |    2.762e-05
     96 |    1.985e-03 |   5.161e-03 |    9.177e-07 |    5.545e-06 |    8.614e-06
    128 |    1.239e-03 |   3.058e-03 |    2.897e-07 |    2.058e-06 |    2.932e-06
    192 |    5.437e-04 |   1.202e-03 |    5.285e-08 |    4.062e-07 |    5.663e-07
    256 |    2.422e-04 |   6.565e-04 |    9.476e-09 |    7.637e-08 |    1.230e-07
    384 |    3.460e-05 |   8.911e-05 |    1.458e-10 |    1.526e-09 |    2.721e-09
    436 |    4.322e-06 |   1.584e-05 |    2.999e-12 |    2.642e-11 |    4.219e-11
    468 |    0.000e+00 |   6.922e-15 |    0.000e+00 |    6.661e-16 |    9.992e-16
    512 |    0.000e+00 |   6.887e-15 |    0.000e+00 |    6.661e-16 |    1.110e-15
    768 |    0.000e+00 |   6.890e-15 |    0.000e+00 |    6.672e-16 |    9.992e-16
   1024 |    0.000e+00 |   6.894e-15 |    0.000e+00 |    6.661e-16 |    9.992e-16

==============================================================================
PER-MODE (2-CHANNEL Re/Im) SVD RANKS AT 1e-9
==============================================================================
    Mode |  k (1 - var <= 1e-9) |   k (rel L2 <= 1e-9)
------------------------------------------------------------------------------
m = -2   |                  131 |                  148
m = -1   |                  187 |                  221
m = +0   |                   87 |                   89
m = +1   |                  187 |                 None
m = +2   |                  132 |                  148
------------------------------------------------------------------------------
     Sum |                  724 |                  606
"""
import torch
import torch.nn as nn

class COOEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_channels = 10
        self.in_length = 2048
        self.latent_channels = 10
        self.latent_length = 50
        self.latent_dim = 500

        self.c1 = nn.Conv1d(10, 20, kernel_size=33, stride=3, padding=48, dilation=3, padding_mode="replicate")  # L -> 683, FOV=97
        self.c2 = nn.Conv1d(20, 40, kernel_size=31, stride=2, padding=45, dilation=3, padding_mode="replicate")  # L -> 342, FOV=367
        self.c3 = nn.Conv1d(40, 80, kernel_size=21, stride=2, padding=40, dilation=4, padding_mode="replicate")  # L -> 171, FOV=847
        self.c4 = nn.Conv1d(80, 160, kernel_size=13, stride=2, padding=18, dilation=3, padding_mode="replicate")  # L -> 86, FOV=1279
        self.c5 = nn.Conv1d(160, 10, kernel_size=9, stride=2, padding=23, dilation=4, padding_mode="replicate")  # L -> 50, FOV=2047
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.c1(x))
        x = self.act(self.c2(x))
        x = self.act(self.c3(x))
        x = self.act(self.c4(x))
        return self.c5(x)


class COODecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_channels = 10
        self.latent_length = 50

        self.u5 = nn.Upsample(size=86, mode="linear", align_corners=False)
        self.c5 = nn.Conv1d(10, 160, kernel_size=9, padding="same", padding_mode="replicate")
        self.u4 = nn.Upsample(size=171, mode="linear", align_corners=False)
        self.c4 = nn.Conv1d(160, 80, kernel_size=13, padding="same", padding_mode="replicate")
        self.u3 = nn.Upsample(size=342, mode="linear", align_corners=False)
        self.c3 = nn.Conv1d(80, 40, kernel_size=21, padding="same", padding_mode="replicate")
        self.u2 = nn.Upsample(size=683, mode="linear", align_corners=False)
        self.c2 = nn.Conv1d(40, 20, kernel_size=31, padding="same", padding_mode="replicate")
        self.u1 = nn.Upsample(size=2048, mode="linear", align_corners=False)
        self.c1 = nn.Conv1d(20, 20, kernel_size=33, padding="same", padding_mode="replicate")
        self.head = nn.Conv1d(20, 10, kernel_size=1)
        self.act = nn.GELU()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 2:
            z = z.view(-1, self.latent_channels, self.latent_length)
        x = z
        x = self.act(self.c5(self.u5(x)))  # L -> 86
        x = self.act(self.c4(self.u4(x)))  # L -> 171
        x = self.act(self.c3(self.u3(x)))  # L -> 342
        x = self.act(self.c2(self.u2(x)))  # L -> 683
        x = self.act(self.c1(self.u1(x)))  # L -> 2048
        return self.head(x)


class LinearMatrices(nn.Module):
    """Stack of ``layers`` bias-free linear latent transforms: ``(B, latent_dim) -> (B, latent_dim)``.

    Size: ``layers * latent_dim^2`` params (PyTorch default init per IRMAE paper).
    For ``latent_dim=24``: 576 params/layer (``layers=4``: 2,304 params, 0.01 MB in fp32).
    """

    def __init__(self, layers= 4 ,latent_dim=500):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(latent_dim, latent_dim, bias=False) for _ in range(layers)]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x



class COOAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = COOEncoder()
        self.flattener = nn.Flatten(start_dim=1)
        self.decoder = COODecoder()
        self.latent_dim = self.encoder.latent_dim
        self.latent_matrices = LinearMatrices()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def lm(self, xz: torch.Tensor) -> torch.Tensor:
        if xz.ndim > 2:
            xz = self.flattener(xz)
        return self.latent_matrices(xz)

    def forward(self, x: torch.Tensor):
        xz = self.encode(x)
        z = self.lm(xz)
        rec = self.decode(z)
        return rec


def init_kaiming_weights(model: nn.Module):
    """Kaiming normal on GELU Conv1d layers; Xavier normal on linear projections & IRMAE stack."""
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
            is_linear_proj = name.endswith("head") or ("encoder" in name and name.endswith("c5"))
            if is_linear_proj:
                nn.init.xavier_normal_(m.weight)
            else:
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
