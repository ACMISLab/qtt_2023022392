/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4323
 * Dataset record id: teacher::codenet_a5788e8a77ee39d6_variant_a::grounded_direct_v1
 * sample_id: codenet_a5788e8a77ee39d6_variant_a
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
int normalize_stride_by_common_divisor(int *arr, int count, int stride, int min_abs_value) {
    if (arr == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int common = 0;
    while (idx < count) {
        int v = arr[idx * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (common == 0) {
                common = v;
            } else {
                int x = common;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                common = x;
            }
        }
        idx++;
    }

    if (common == 0) {
        return 0;
    }

    idx = 0;
    int changed = 0;
    while (idx < count) {
        int *p = arr + idx * stride;
        int x = *p;
        int ax = (x < 0) ? -x : x;

        if (ax >= min_abs_value && ax % common == 0) {
            *p = x / common;
            changed++;
        } else if (ax < min_abs_value) {
            *p = 0;
        } else {
            *p = x - (x % common);
            changed++;
        }

        idx++;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_stride_by_common_divisor(int *arr, int count, int stride, int min_abs_value) {
    if (arr == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int common = 0;
    while (idx < count) {
        int v = arr[idx * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (common == 0) {
                common = v;
            } else {
                int x = common;
                int y = v;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                common = x;
            }
        }
        idx++;
    }

    if (common == 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t count_u = (size_t)count;
    const size_t vlmax = __riscv_vsetvl_e32m1(count_u);

    vint32m1_t changed_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    size_t i = 0;

    for (; i + vlmax <= count_u; i += vlmax) {
        int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t x = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(x, 31, vlmax);
        vint32m1_t ax = __riscv_vxor_vv_i32m1(x, sign, vlmax);
        ax = __riscv_vsub_vv_i32m1(ax, sign, vlmax);

        vbool32_t m_small = __riscv_vmslt_vx_i32m1_b32(ax, min_abs_value, vlmax);
        vbool32_t m_large = __riscv_vmnot_m_b32(m_small, vlmax);

        vint32m1_t rem = __riscv_vrem_vx_i32m1(x, common, vlmax);
        vint32m1_t res = __riscv_vsub_vv_i32m1(x, rem, vlmax);

        vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
        m_div = __riscv_vmand_mm_b32(m_div, m_large, vlmax);

        vint32m1_t div = __riscv_vdiv_vx_i32m1(x, common, vlmax);
        vint32m1_t tmp = __riscv_vsub_vv_i32m1(div, res, vlmax);
        res = __riscv_vadd_vv_i32m1_m(m_div, res, tmp, vlmax);

        tmp = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vlmax), res, vlmax);
        res = __riscv_vadd_vv_i32m1_m(m_small, res, tmp, vlmax);

        __riscv_vsse32_v_i32m1(base, byte_stride, res, vlmax);
        changed_acc = __riscv_vadd_vx_i32m1_m(m_large, changed_acc, 1, vlmax);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(changed_acc, vzero, vlmax);
    int changed = __riscv_vmv_x_s_i32m1_i32(red);

    for (; i < count_u; ++i) {
        int *p = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        int x = *p;
        int ax = (x < 0) ? -x : x;

        if (ax >= min_abs_value && ax % common == 0) {
            *p = x / common;
            changed++;
        } else if (ax < min_abs_value) {
            *p = 0;
        } else {
            *p = x - (x % common);
            changed++;
        }
    }

    return changed;
}
