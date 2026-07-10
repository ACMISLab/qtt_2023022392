/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5477
 * Dataset record id: teacher::codenet_d9d094390ebbaf88_variant_a::grounded_direct_v1
 * sample_id: codenet_d9d094390ebbaf88_variant_a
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
int prime_stride_reduce(const int *src, int *dst, int n, int stride, int base_offset) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    int prime_seen = 0;

    for (int i = 0; i < n; ++i) {
        const int *p = src + i * stride;
        int x = *p;
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; d <= x / d; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            prime_seen += 1;
            dst[i] = x + base_offset + prime_seen;
        } else {
            int ax = (x < 0) ? -x : x;
            dst[i] = base_offset - (ax % 7) - i;
        }

        total += dst[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_reduce(const int *src, int *dst, int n, int stride, int base_offset)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    int prime_seen = 0;
    const int *p = src;

    for (int i = 0; i < n; ++i) {
        int x = *p;
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            int max_d = (int)__builtin_sqrt((double)x);
            while ((int64_t)max_d * (int64_t)max_d > (int64_t)x) {
                --max_d;
            }
            while ((int64_t)(max_d + 1) * (int64_t)(max_d + 1) <= (int64_t)x) {
                ++max_d;
            }

            if (max_d >= 3) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(((max_d - 3) >> 1) + 1));
                vuint32m1_t vx_u = __riscv_vmv_v_x_u32m1((uint32_t)x, vlmax);
                vbool32_t m_any = __riscv_vmseq_vx_u32m1_b32(vx_u, 0, vlmax);

                int d = 3;
                while (d <= max_d) {
                    int remaining = max_d - d;
                    size_t cnt = (size_t)((remaining >> 1) + 1);
                    size_t vl = __riscv_vsetvl_e32m1(cnt);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t voffs = __riscv_vsll_vx_u32m1(vid, 1, vl);
                    vuint32m1_t vdivs = __riscv_vadd_vx_u32m1(voffs, (uint32_t)d, vl);

                    vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vx_u, vdivs, vl);
                    vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
                    m_any = __riscv_vmor_mm_b32(m_any, m0, vl);

                    d += (int)(vl << 1);
                }

                is_prime = (__riscv_vcpop_m_b32(m_any, vlmax) == 0);
            }
        }

        int y;
        if (is_prime) {
            prime_seen += 1;
            y = x + base_offset + prime_seen;
        } else {
            int ax = (x < 0) ? -x : x;
            y = base_offset - (ax % 7) - i;
        }

        dst[i] = y;
        total += y;
        p += stride;
    }

    return total;
}
