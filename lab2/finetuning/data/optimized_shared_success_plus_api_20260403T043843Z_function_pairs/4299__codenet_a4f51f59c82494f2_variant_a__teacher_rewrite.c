/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4299
 * Dataset record id: teacher::codenet_a4f51f59c82494f2_variant_a::grounded_direct_v1
 * sample_id: codenet_a4f51f59c82494f2_variant_a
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
int strided_log_reduce(const int *data, int length, int base, int stride, int cutoff, int *levels) {
    int i = 0;
    int score = 0;
    int limit = cutoff < 0 ? 0 : cutoff;

    if (data == 0 || length <= 0 || base <= 1 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        const int *ptr = data + i;
        int value = *ptr;
        int step = 0;

        while (value > limit) {
            value /= base;
            step++;
        }

        if (levels != 0) {
            levels[i] = step;
        }

        if ((*ptr & 1) == 0) {
            score += step;
        } else if (step > 0) {
            score += step + 1;
        }

        i += stride;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_log_reduce(const int *data, int length, int base, int stride, int cutoff, int *levels) {
    int score = 0;
    int limit = cutoff < 0 ? 0 : cutoff;

    if (data == 0 || length <= 0 || base <= 1 || stride <= 0) {
        return 0;
    }

    if (stride != 1) {
        int i = 0;
        while (i < length) {
            const int *ptr = data + i;
            int value = *ptr;
            int step = 0;

            while (value > limit) {
                value /= base;
                step++;
            }

            if (levels != 0) {
                levels[i] = step;
            }

            if ((*ptr & 1) == 0) {
                score += step;
            } else if (step > 0) {
                score += step + 1;
            }

            i += stride;
        }

        return score;
    }

    const size_t n = (size_t)length;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t vorig = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vint32m1_t vcur = vorig;
        vint32m1_t vstep = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t active = __riscv_vmsgt_vx_i32m1_b32(vcur, limit, vl);
        while (__riscv_vfirst_m_b32(active, vl) >= 0) {
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vcur, base, vl);
            vcur = __riscv_vmerge_vvm_i32m1(vcur, vdiv, active, vl);

            vint32m1_t vstep_plus = __riscv_vadd_vx_i32m1(vstep, 1, vl);
            vstep = __riscv_vmerge_vvm_i32m1(vstep, vstep_plus, active, vl);

            active = __riscv_vmsgt_vx_i32m1_b32(vcur, limit, vl);
        }

        if (levels != 0) {
            __riscv_vse32_v_i32m1((int32_t *)(levels + i), vstep, vl);
        }

        vint32m1_t vodd = __riscv_vand_vx_i32m1(vorig, 1, vl);
        vbool32_t mstep_pos = __riscv_vmsgt_vx_i32m1_b32(vstep, 0, vl);
        vint32m1_t vstep_pos =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, mstep_pos, vl);
        vint32m1_t vadd1 = __riscv_vand_vv_i32m1(vodd, vstep_pos, vl);
        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vstep, vadd1, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        i += vl;
    }

    vint32m1_t vred =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
