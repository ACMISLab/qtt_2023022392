/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3227
 * Dataset record id: teacher::codenet_7a598f7e597c4c2b_variant_a::grounded_direct_v1
 * sample_id: codenet_7a598f7e597c4c2b_variant_a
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
int stride_conditional_gcd_reduce(const int *data, int length, int stride, int threshold, int *selected_count) {
    int i = 0;
    int gcd_acc = 0;
    int count = 0;

    if (selected_count) {
        *selected_count = 0;
    }
    if (!data || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        int v = data[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v > threshold) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                int x = gcd_acc;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                gcd_acc = x;
            }
            count++;
        } else if ((v & 1) != 0 && gcd_acc > 1) {
            gcd_acc -= 1;
        }

        i++;
    }

    if (selected_count) {
        *selected_count = count;
    }
    return gcd_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_gcd_reduce(const int *data, int length, int stride, int threshold, int *selected_count)
{
    int gcd_acc = 0;
    int count = 0;

    if (selected_count) {
        *selected_count = 0;
    }
    if (!data || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    for (; i < length; ++i) {
        int v = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v < 0) {
            v = -v;
        }

        if (v > threshold) {
            if (gcd_acc == 0) {
                gcd_acc = v;
            } else {
                int x = gcd_acc;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                gcd_acc = x;
            }
            count++;
        } else if ((v & 1) != 0 && gcd_acc > 1) {
            gcd_acc -= 1;
        }

        if (gcd_acc == 1) {
            i++;
            break;
        }
    }

    if (gcd_acc == 1 && i < length) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i < length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
            vint32m1_t vraw =
                __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(vraw, 31, vl);
            vint32m1_t xored = __riscv_vxor_vv_i32m1(vraw, sign, vl);
            vint32m1_t vabs = __riscv_vsub_vv_i32m1(xored, sign, vl);

            vbool32_t msel = __riscv_vmsgt_vx_i32m1_b32(vabs, threshold, vl);
            vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vzero, 1, msel, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, vsel, vl);

            i += (int)vl;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
        count += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (selected_count) {
        *selected_count = count;
    }
    return gcd_acc;
}
