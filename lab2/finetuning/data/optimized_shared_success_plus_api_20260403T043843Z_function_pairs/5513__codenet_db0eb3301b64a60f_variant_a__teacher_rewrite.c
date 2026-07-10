/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5513
 * Dataset record id: teacher::codenet_db0eb3301b64a60f_variant_a::grounded_direct_v1
 * sample_id: codenet_db0eb3301b64a60f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int gather_stride_primes(const int *src, int n, int stride, int *primes, int *flags, long long *score)
{
    int count = 0;
    long long acc = 0;

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        int x = src[i * stride];
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && d <= x / d; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            primes[count++] = x;
            acc += (long long)x * (i + 1);
        } else if (x > 0 && (i % 3 == 0)) {
            acc -= x;
        }
    }

    if (score) {
        *score = acc;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_stride_primes(const int *src, int n, int stride, int *primes, int *flags, long long *score)
{
    int count = 0;
    long long acc = 0;

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        const int x = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        int is_prime = (x >= 2);

        if (is_prime) {
            if ((x & 1) == 0) {
                is_prime = (x == 2);
            } else {
                int d = 3;
                while (d <= x / d) {
                    const int q = x / d;
                    const int remaining = (q - d) / 2 + 1;
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, 2u, vl);
                    const vuint32m1_t vdiv_u = __riscv_vadd_vx_u32m1(voff, (uint32_t)d, vl);
                    const vint32m1_t vdiv = __riscv_vreinterpret_v_u32m1_i32m1(vdiv_u);
                    const vint32m1_t vxv = __riscv_vmv_v_x_i32m1((int32_t)x, vl);

                    const vint32m1_t vrem = __riscv_vrem_vv_i32m1(vxv, vdiv, vl);
                    const vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                    if (__riscv_vfirst_m_b32(mz, vl) >= 0) {
                        is_prime = 0;
                        break;
                    }

                    d += (int)(2 * vl);
                }
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            primes[count++] = x;
            acc += (long long)x * (long long)(i + 1);
        } else if (x > 0 && ((i % 3) == 0)) {
            acc -= (long long)x;
        }
    }

    if (score) {
        *score = acc;
    }

    return count;
}
