/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1917
 * Dataset record id: teacher::codenet_44b1bdd7a9ffcdc5_variant_a::grounded_direct_v1
 * sample_id: codenet_44b1bdd7a9ffcdc5_variant_a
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
int stride_conditional_gcd_normalize(int *data, int n, int stride, int threshold) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int gcd_acc = 0;

    while (idx < n) {
        int x = data[idx];
        int ax = x < 0 ? -x : x;

        if (ax != 0) {
            if (gcd_acc == 0) {
                gcd_acc = ax;
            } else {
                int p = gcd_acc;
                int q = ax;
                while (p != q) {
                    if (p > q) {
                        p -= q;
                    } else {
                        q -= p;
                    }
                }
                gcd_acc = p;
            }
        }

        if (data[idx] > threshold && gcd_acc > 1 && data[idx] % gcd_acc == 0) {
            data[idx] /= gcd_acc;
        }

        idx += stride;
    }

    return gcd_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_gcd_normalize(int *data, int n, int stride, int threshold)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int gcd_acc = 0;
    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t stride_elems = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = stride_elems * (ptrdiff_t)sizeof(int);
    int i = 0;

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        int *base = data + (ptrdiff_t)i * stride_elems;
        int gcd_prefix[vl];

        for (size_t lane = 0; lane < vl; ++lane) {
            int x = base[(ptrdiff_t)lane * stride_elems];
            int ax = x < 0 ? -x : x;

            if (ax != 0) {
                if (gcd_acc == 0) {
                    gcd_acc = ax;
                } else {
                    int p = gcd_acc;
                    int q = ax;
                    while (q != 0) {
                        int t = p % q;
                        p = q;
                        q = t;
                    }
                    gcd_acc = p;
                }
            }

            gcd_prefix[lane] = gcd_acc;
        }

        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vg = __riscv_vle32_v_i32m1(gcd_prefix, vl);

        vbool32_t m_x = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);
        vbool32_t m_g = __riscv_vmsgt_vx_i32m1_b32(vg, 1, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vx, vg, vl);
        vbool32_t m_r = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vbool32_t m = __riscv_vmand_mm_b32(m_x, m_g, vl);
        m = __riscv_vmand_mm_b32(m, m_r, vl);

        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vx, vg, vl);
        vint32m1_t out = __riscv_vmerge_vvm_i32m1(vx, vq, m, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, out, vl);
        i += (int)vl;
    }

    return gcd_acc;
}
