/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4404
 * Dataset record id: teacher::codenet_aa36404b98a233ed_variant_a::grounded_direct_v1
 * sample_id: codenet_aa36404b98a233ed_variant_a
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
int accumulate_shifted_diff(const int *a, int a_len, const int *b, int b_len, int stride, int clamp, int *out) {
    if (a_len <= 1 || b_len <= 0 || stride <= 0) {
        return 0;
    }

    const int *shifted = a + 1;
    int acc = 0;
    int limit = a_len - 1;

    for (int i = 0; i < limit; ++i) {
        int bi = i * stride;
        if (bi >= b_len) {
            break;
        }

        int v = shifted[i] - b[bi];
        if (v > clamp) {
            acc += v;
            if (out) {
                out[i] = v;
            }
        } else {
            acc -= (clamp - v);
            if (out) {
                out[i] = 0;
            }
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_shifted_diff(const int *a, int a_len, const int *b, int b_len, int stride, int clamp, int *out)
{
    if (a_len <= 1 || b_len <= 0 || stride <= 0) {
        return 0;
    }

    int limit = a_len - 1;
    int max_i_from_b = (b_len - 1) / stride;
    int count = limit < (max_i_from_b + 1) ? limit : (max_i_from_b + 1);
    if (count <= 0) {
        return 0;
    }

    const int *shifted = a + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vclamp = __riscv_vmv_v_x_i32m1(clamp, vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(shifted + i), vlmax);
        vint32m1_t vb =
            __riscv_vlse32_v_i32m1((const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vlmax);

        vint32m1_t v = __riscv_vsub_vv_i32m1(va, vb, vlmax);
        vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, clamp, vlmax);

        if (out) {
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vlmax);
        }

        vint32m1_t vsub = __riscv_vsub_vx_i32m1(v, clamp, vlmax);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vclamp, m, vlmax);
        vint32m1_t vadd = __riscv_vadd_vv_i32m1(vsub, vsel, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vlmax);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int acc = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; i < count; ++i) {
        int v = shifted[i] - b[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v > clamp) {
            acc += v;
            if (out) {
                out[i] = v;
            }
        } else {
            acc -= (clamp - v);
            if (out) {
                out[i] = 0;
            }
        }
    }

    return acc;
}
