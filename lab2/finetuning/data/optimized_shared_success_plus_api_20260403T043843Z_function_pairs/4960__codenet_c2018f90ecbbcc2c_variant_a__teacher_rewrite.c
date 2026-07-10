/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4960
 * Dataset record id: teacher::codenet_c2018f90ecbbcc2c_variant_a::grounded_direct_v1
 * sample_id: codenet_c2018f90ecbbcc2c_variant_a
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
int prime_stride_conditional_reduce(const int *src, int *dst, int n, int stride) {
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    int prime_sum = 0;
    int running = 0;

    for (int i = 0; i < n; ++i) {
        int x = src[i * stride];
        int is_prime = (x >= 2);

        for (int d = 2; is_prime && d * d <= x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            running += x;
            prime_sum += x;
        } else if (x > 1) {
            running -= x / 2;
        } else {
            running -= 1;
        }

        if (running < 0) {
            running = 0;
        }

        dst[i] = running;
    }

    return prime_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_conditional_reduce(const int *src, int *dst, int n, int stride)
{
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    int prime_sum = 0;
    int running = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < n; ++i) {
        int x = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        int is_prime = (x >= 2);

        if (is_prime) {
            const uint32_t ux = (uint32_t)x;
            int d = 2;
            while (is_prime && (long long)d * (long long)d <= (long long)x) {
                size_t vl = vlmax;
                int last = d + (int)vl - 1;
                while ((long long)last * (long long)last > (long long)x) {
                    --vl;
                    --last;
                }

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vid, (uint32_t)d, vl);
                vuint32m1_t vx = __riscv_vmv_v_x_u32m1(ux, vl);
                vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vx, vdiv, vl);
                vbool32_t mzero = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);

                if (__riscv_vcpop_m_b32(mzero, vl) != 0) {
                    is_prime = 0;
                    break;
                }

                d += (int)vl;
            }
        }

        if (is_prime) {
            running += x;
            prime_sum += x;
        } else if (x > 1) {
            running -= x / 2;
        } else {
            running -= 1;
        }

        if (running < 0) {
            running = 0;
        }

        dst[i] = running;
    }

    return prime_sum;
}
