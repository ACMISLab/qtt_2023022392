/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1678
 * Dataset record id: teacher::codenet_3bdac8445842472d_variant_a::grounded_direct_v1
 * sample_id: codenet_3bdac8445842472d_variant_a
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
int detect_strided_quad_matches(const int *src, int len, int stride, int target, int *score) {
    if (src == 0 || score == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int matched = 0;
    int limit = len - 3 * stride;

    if (limit <= 0) {
        for (int i = 0; i < len; ++i) {
            score[i] = 0;
        }
        return 0;
    }

    for (int i = 0; i < limit; ++i) {
        const int *base = src + i;
        int sum = base[0] + base[stride] + base[2 * stride] + base[3 * stride];

        if (sum == target) {
            score[i] = 1;
            matched += 1;
        } else if (sum < target) {
            score[i] = target - sum;
        } else {
            score[i] = -(sum - target);
        }
    }

    for (int i = limit; i < len; ++i) {
        score[i] = 0;
    }

    return matched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int detect_strided_quad_matches(const int *src, int len, int stride, int target, int *score)
{
    if (src == 0 || score == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int limit = len - 3 * stride;

    if (limit <= 0) {
        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            __riscv_vse32_v_i32m1((int32_t *)(score + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
            i += (int)vl;
        }
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vuint32m1_t vmatch_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));

        const int32_t *p0 = (const int32_t *)(src + i);
        const int32_t *p1 = (const int32_t *)(src + i + stride);
        const int32_t *p2 = (const int32_t *)(src + i + 2 * stride);
        const int32_t *p3 = (const int32_t *)(src + i + 3 * stride);

        vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0, v1, vl), __riscv_vadd_vv_i32m1(v2, v3, vl),
                                                vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(target, vl), vsum, vl);
        vint32m1_t vscore = __riscv_vmerge_vxm_i32m1(vdiff, 1, meq, vl);
        __riscv_vse32_v_i32m1((int32_t *)(score + i), vscore, vl);

        vuint32m1_t vadd = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, meq, vl);
        vmatch_acc = __riscv_vadd_vv_u32m1(vmatch_acc, vadd, vl);

        i += (int)vl;
    }

    i = limit;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        __riscv_vse32_v_i32m1((int32_t *)(score + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vmatch_acc, vzero, vlmax);
    int matched = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
    return matched;
}
