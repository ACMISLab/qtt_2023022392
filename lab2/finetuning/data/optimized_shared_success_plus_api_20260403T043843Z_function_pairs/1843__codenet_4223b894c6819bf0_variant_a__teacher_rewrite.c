/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1843
 * Dataset record id: teacher::codenet_4223b894c6819bf0_variant_a::grounded_direct_v1
 * sample_id: codenet_4223b894c6819bf0_variant_a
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
int reduce_strided_gcd(const int *data, int n, int stride, int threshold, int *count_ge_threshold) {
    int i = 0;
    int g = 0;
    int count = 0;

    while (i < n) {
        int v = data[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v >= threshold) {
            count += 1;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
        }

        i += 1;
    }

    if (count_ge_threshold != 0) {
        *count_ge_threshold = count;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_gcd(const int *data, int n, int stride, int threshold, int *count_ge_threshold)
{
    int g = 0;
    int count = 0;

    if (n > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        int vec_w = (int)vl;
        if (vec_w <= 0) {
            vec_w = 1;
        }
        int vec_end = n - (n % vec_w);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcnt = vzero;

        const int *base = data;
        for (int i = 0; i < vec_end; i += vec_w) {
            vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, mneg, vl);

            vbool32_t m_lt_thr = __riscv_vmslt_vx_i32m1_b32(vabs, threshold, vl);
            vbool32_t m_ge_thr = __riscv_vmnot_m_b32(m_lt_thr, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m_ge_thr, vcnt, 1, vl);

            base += (ptrdiff_t)vec_w * (ptrdiff_t)stride;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);
        int32_t cnt_vec = 0;
        __riscv_vse32_v_i32m1(&cnt_vec, red, __riscv_vsetvl_e32m1(1));
        count += (int)cnt_vec;

        for (int i = vec_end; i < n; ++i) {
            int v = *base;
            if (v < 0) {
                v = -v;
            }
            if (v >= threshold) {
                count += 1;
            }
            base += stride;
        }

        const int *p = data;
        for (int i = 0; i < n; ++i) {
            int v = *p;
            if (v < 0) {
                v = -v;
            }

            if (v != 0) {
                if (g == 0) {
                    g = v;
                } else {
                    int x = g;
                    int y = v;
                    while (y != 0) {
                        int r = x % y;
                        x = y;
                        y = r;
                    }
                    g = x;
                }
            }
            p += stride;
        }
    }

    if (count_ge_threshold != 0) {
        *count_ge_threshold = count;
    }

    return g;
}
