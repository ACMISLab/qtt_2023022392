/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4998
 * Dataset record id: teacher::codenet_c3d6c7e376f2d53c_variant_a::grounded_direct_v1
 * sample_id: codenet_c3d6c7e376f2d53c_variant_a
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
int damp_multiples_and_score(int *arr, int n, int from, int to, int decay) {
    if (arr == 0 || n <= 0 || decay < 0) {
        return 0;
    }
    if (from < 0) {
        from = 0;
    }
    if (to >= n) {
        to = n - 1;
    }
    if (from >= to) {
        return 0;
    }

    int changed = 0;
    int total_drop = 0;

    for (int i = from + 1; i <= to && i <= to / i; ++i) {
        if (arr[i] > 0) {
            for (int j = i + i; j <= to; j += i) {
                int before = arr[j];
                if (before > 0) {
                    int after = before - decay;
                    if (after < 0) {
                        after = 0;
                    }
                    arr[j] = after;
                    if (after != before) {
                        total_drop += (before - after);
                        changed++;
                    }
                }
            }
        }
    }

    return changed == 0 ? 0 : total_drop / changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int damp_multiples_and_score(int *arr, int n, int from, int to, int decay)
{
    if (arr == 0 || n <= 0 || decay < 0) {
        return 0;
    }
    if (from < 0) {
        from = 0;
    }
    if (to >= n) {
        to = n - 1;
    }
    if (from >= to) {
        return 0;
    }
    if (decay == 0) {
        return 0;
    }

    int changed = 0;
    int total_drop = 0;

    for (int i = from + 1; i <= to && i <= to / i; ++i) {
        if (arr[i] <= 0) {
            continue;
        }

        int j = i + i;
        if (j > to) {
            continue;
        }

        int remaining = (to - j) / i + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vdrop_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vchg_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        long stride = (long)i * (long)sizeof(int);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vbefore = __riscv_vlse32_v_i32m1((const int32_t *)(arr + j), stride, vl);
            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vbefore, 0, vl);

            vint32m1_t vafter = __riscv_vsub_vx_i32m1(vbefore, decay, vl);
            vint32m1_t vafter0 = __riscv_vmax_vx_i32m1(vafter, 0, vl);
            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vbefore, vafter0, mpos, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(arr + j), stride, vnew, vl);

            vint32m1_t vdrop = __riscv_vsub_vv_i32m1(vbefore, vnew, vl);
            vdrop_acc = __riscv_vadd_vv_i32m1_tu(vdrop_acc, vdrop_acc, vdrop, vl);

            vint32m1_t vchg = __riscv_vmv_v_x_i32m1(0, vl);
            vchg = __riscv_vmerge_vxm_i32m1(vchg, 1, mpos, vl);
            vchg_acc = __riscv_vadd_vv_i32m1_tu(vchg_acc, vchg_acc, vchg, vl);

            remaining -= (int)vl;
            j += (int)vl * i;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vdrop_sum_v = __riscv_vredsum_vs_i32m1_i32m1(vdrop_acc, vzero, vlmax);
        vint32m1_t vchg_sum_v = __riscv_vredsum_vs_i32m1_i32m1(vchg_acc, vzero, vlmax);
        total_drop += (int)__riscv_vmv_x_s_i32m1_i32(vdrop_sum_v);
        changed += (int)__riscv_vmv_x_s_i32m1_i32(vchg_sum_v);
    }

    return changed == 0 ? 0 : total_drop / changed;
}
