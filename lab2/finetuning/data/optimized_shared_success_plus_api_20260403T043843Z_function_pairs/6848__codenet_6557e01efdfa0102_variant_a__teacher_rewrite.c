/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6848
 * Dataset record id: teacher::codenet_6557e01efdfa0102_variant_a::grounded_direct_v1
 * sample_id: codenet_6557e01efdfa0102_variant_a
 * split: val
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
int score_strided_pair_matches(const int *arr, int len, int n, int a, int b, int stride) {
    int target = n - a - b;
    int hits = 0;
    int drift = 0;

    if (arr == 0 || len <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i + stride < len; i += stride) {
        const int *base = arr + i;
        int pair_sum = base[0] + base[stride];

        if (pair_sum == target) {
            hits++;
            drift += base[0] - base[stride];
        } else if (pair_sum < target) {
            drift += target - pair_sum;
        } else {
            drift -= pair_sum - target;
        }
    }

    if (drift > len) {
        hits++;
    } else if (drift < -len && hits > 0) {
        hits--;
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_pair_matches(const int *arr, int len, int n, int a, int b, int stride)
{
    int target = n - a - b;
    int hits = 0;
    int drift = 0;

    if (arr == 0 || len <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int pair_count = (len - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint64m2_t vdrift_acc = __riscv_vmv_v_x_i64m2(0, vlmax64);
    vint64m2_t vhits_acc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int i = 0; i < pair_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - i));

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(arr + i * stride, byte_stride, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(arr + (i + 1) * stride, byte_stride, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);

        vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);
        vint32m1_t vdrift = __riscv_vsub_vv_i32m1(vtarget, vsum, vl);
        vdrift = __riscv_vsub_vv_i32m1_mu(m_eq, vdrift, v0, v1, vl);

        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_eq, vl);

        vdrift_acc = __riscv_vadd_vv_i64m2_tu(vdrift_acc, vdrift_acc, __riscv_vwadd_vx_i64m2(vdrift, 0, vl), vl);
        vhits_acc = __riscv_vadd_vv_i64m2_tu(vhits_acc, vhits_acc, __riscv_vwadd_vx_i64m2(vhit, 0, vl), vl);

        i += (int)vl;
    }

    drift = (int)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vdrift_acc, __riscv_vmv_s_x_i64m1(0, vlmax64), vlmax64));
    hits = (int)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vhits_acc, __riscv_vmv_s_x_i64m1(0, vlmax64), vlmax64));

    if (drift > len) {
        hits++;
    } else if (drift < -len && hits > 0) {
        hits--;
    }

    return hits;
}
