/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2080
 * Dataset record id: teacher::codenet_4af817dc4a094da9_variant_a::grounded_direct_v1
 * sample_id: codenet_4af817dc4a094da9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_gcd_strided_filtered(const int *data, int n, int stride, int threshold) {
    int i = 0;
    int g = 0;

    if (data == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    while (i < n) {
        int v = *(data + i);
        if (v < 0) v = -v;

        if (v >= threshold) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
                if (g == 1) break;
            }
        } else if (v != 0 && g == 0) {
            g = v;
        }

        i += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_gcd_strided_filtered(const int *data, int n, int stride, int threshold)
{
    if (data == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int g0 = 0;
    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0) v = -v;
        if (v != 0) {
            g0 = v;
            break;
        }
    }
    if (g0 == 0) return 0;
    if (g0 == 1) return 1;

    int count_total = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    const int vlmax = (int)vl;
    vint32m1_t gvec = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = gvec;

    int full_blocks = count_total / vlmax;
    int tail_count = count_total - full_blocks * vlmax;

    int base = 0;
    for (int b = 0; b < full_blocks; ++b) {
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(data + base), byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        v = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
        vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, mge, vl);

        vint32m1_t a = gvec;
        vint32m1_t bvec = v;
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(bvec, 0, vl);
        while (__riscv_vfirst_m_b32(m, vl) >= 0) {
            vint32m1_t r = __riscv_vrem_vv_i32m1_m(m, a, bvec, vl);
            a = __riscv_vmerge_vvm_i32m1(a, bvec, m, vl);
            bvec = __riscv_vmerge_vvm_i32m1(bvec, r, m, vl);
            m = __riscv_vmsne_vx_i32m1_b32(bvec, 0, vl);
        }
        gvec = a;

        base += stride * vlmax;
    }

    int gthr_tail = 0;
    for (int t = 0; t < tail_count; ++t) {
        int v = data[base + t * stride];
        if (v < 0) v = -v;
        if (v >= threshold && v != 0) {
            if (gthr_tail == 0) {
                gthr_tail = v;
            } else {
                int a = gthr_tail;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                gthr_tail = a;
                if (gthr_tail == 1) break;
            }
        }
    }

    int32_t gb[vlmax];
    __riscv_vse32_v_i32m1(gb, gvec, vl);
    int gthr = 0;
    for (int k = 0; k < vlmax; ++k) {
        int v = (int)gb[k];
        if (v == 0) continue;
        if (gthr == 0) {
            gthr = v;
        } else {
            int a = gthr;
            int b = v;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            gthr = a;
            if (gthr == 1) break;
        }
    }

    if (gthr_tail != 0) {
        if (gthr == 0) {
            gthr = gthr_tail;
        } else {
            int a = gthr;
            int b = gthr_tail;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            gthr = a;
        }
    }

    if (gthr == 0) return g0;
    {
        int a = g0;
        int b = gthr;
        while (b != 0) {
            int r = a % b;
            a = b;
            b = r;
        }
        return a;
    }
}
