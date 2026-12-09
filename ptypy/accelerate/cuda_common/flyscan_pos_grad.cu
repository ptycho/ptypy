/** flyscan_pos_grad kernel.
 *
 * Per-POD position gradient and Gauss-Newton curvature for fly-scan
 * trajectory refinement (gaussian noise model). One block per POD
 * (frame * nmodes + mode), reducing over the detector pixels.
 *
 *   J_c = 2 Re[conj(f) * d_c],  d_0 = a, d_1 = b
 *   R   = 2 w (Imodel - I) fic,  C = 2 w fic^2   (Imodel includes fic)
 *   out = [sum R J_0, sum R J_1, sum C J_0 J_0, sum C J_0 J_1, sum C J_1 J_1]
 *
 * Data types:
 * - IN_TYPE: the data type for the inputs (float or double)
 * - OUT_TYPE: the data type for the outputs (float or double)
 * - MATH_TYPE: the data type used for computation
 * - ACC_TYPE: the data type used for the reduction
 */

#include "common.cuh"

extern "C" __global__ void flyscan_pos_grad(const complex<IN_TYPE>* f,
                                            const complex<IN_TYPE>* a,
                                            const complex<IN_TYPE>* b,
                                            const IN_TYPE* Imodel,
                                            const IN_TYPE* I,
                                            const IN_TYPE* w,
                                            const IN_TYPE* fic,
                                            OUT_TYPE* out,
                                            int nmodes,
                                            int M,
                                            int N)
{
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int pod = blockIdx.x;
  int frame = pod / nmodes;
  __shared__ ACC_TYPE sv[5][BDIM_X * BDIM_Y];

  int shidx = ty * blockDim.x + tx;
  ACC_TYPE g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
  MATH_TYPE fc = MATH_TYPE(fic[frame]);

  for (int m = ty; m < M; m += blockDim.y)
  {
    for (int n = tx; n < N; n += blockDim.x)
    {
      int fidx = frame * M * N + m * N + n;
      int pidx = pod * M * N + m * N + n;
      complex<MATH_TYPE> ff = f[pidx];
      complex<MATH_TYPE> aa = a[pidx];
      complex<MATH_TYPE> bb = b[pidx];
      MATH_TYPE J0 = MATH_TYPE(2) * (ff.real() * aa.real() + ff.imag() * aa.imag());
      MATH_TYPE J1 = MATH_TYPE(2) * (ff.real() * bb.real() + ff.imag() * bb.imag());
      MATH_TYPE ww = MATH_TYPE(w[fidx]);
      MATH_TYPE R = MATH_TYPE(2) * ww * (MATH_TYPE(Imodel[fidx]) - MATH_TYPE(I[fidx])) * fc;
      MATH_TYPE C = MATH_TYPE(2) * ww * fc * fc;
      g0 += ACC_TYPE(R * J0);
      g1 += ACC_TYPE(R * J1);
      h00 += ACC_TYPE(C * J0 * J0);
      h01 += ACC_TYPE(C * J0 * J1);
      h11 += ACC_TYPE(C * J1 * J1);
    }
  }

  sv[0][shidx] = g0;
  sv[1][shidx] = g1;
  sv[2][shidx] = h00;
  sv[3][shidx] = h01;
  sv[4][shidx] = h11;
  __syncthreads();

  int c = BDIM_X * BDIM_Y;
  while (c > 1)
  {
    int half = c / 2;
    if (shidx < half)
    {
      for (int k = 0; k < 5; ++k)
        sv[k][shidx] += sv[k][c - shidx - 1];
    }
    __syncthreads();
    c = c - half;
  }

  if (shidx < 5)
  {
    out[pod * 5 + shidx] = OUT_TYPE(sv[shidx][0]);
  }
}
