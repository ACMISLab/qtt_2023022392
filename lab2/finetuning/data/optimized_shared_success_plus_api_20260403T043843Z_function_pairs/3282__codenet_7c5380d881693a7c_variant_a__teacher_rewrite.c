/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3282
 * Dataset record id: teacher::codenet_7c5380d881693a7c_variant_a::grounded_direct_v1
 * sample_id: codenet_7c5380d881693a7c_variant_a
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
int count_strided_quad_sums(const int *data, int n, int stride, int target, int *trend, int trend_len) {
    if (data == 0 || trend == 0 || n <= 0 || stride <= 0 || trend_len <= 0) {
        return 0;
    }

    for (int i = 0; i < trend_len; ++i) {
        trend[i] = 0;
    }

    int matches = 0;
    int end = n - 3 * stride;
    if (end <= 0) {
        return 0;
    }

    for (int i = 0; i < end; ++i) {
        const int *p = data + i;
        int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
        int slot = i % trend_len;

        if (sum == target) {
            ++matches;
            trend[slot] += 1;
        } else if (sum < target) {
            trend[slot] -= (target - sum);
        } else {
            trend[slot] += (sum - target);
        }
    }

    for (int i = 1; i < trend_len; ++i) {
        if (trend[i - 1] > 0 && trend[i] < trend[i - 1]) {
            trend[i] = trend[i - 1];
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quad_sums(const int *data, int n, int stride, int target, int *trend, int trend_len)
{
    if (data == 0 || trend == 0 || n <= 0 || stride <= 0 || trend_len <= 0) {
        return 0;
    }

    int t = 0;
    while (t < trend_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(trend_len - t));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(&trend[t], vz, vl);
        t += (int)vl;
    }

    int end = n - 3 * stride;
    if (end <= 0) {
        return 0;
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)end);
    vuint32m1_t vmatch = __riscv_vmv_v_x_u32m1(0, vl_acc);

    int i = 0;
    while (i < end) {
        int slot = i % trend_len;
        size_t max_vl = (size_t)(end - i);
        size_t contig = (size_t)(trend_len - slot);
        if (max_vl > contig) max_vl = contig;
        size_t vl = __riscv_vsetvl_e32m1(max_vl);

        const int *base = data + i;
        const int *base1 = base + stride;
        const int *base2 = base + 2 * stride;
        const int *base3 = base + 3 * stride;

        vint32m1_t v0 = __riscv_vle32_v_i32m1(base, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(base1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(base2, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(base3, vl);

        vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v3, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);

        vmatch = __riscv_vadd_vx_u32m1_m(meq, vmatch, 1, vl);

        vint32m1_t vtrend = __riscv_vle32_v_i32m1(&trend[slot], vl);
        vint32m1_t vnew = __riscv_vadd_vv_i32m1(vtrend, vdiff, vl);
        vnew = __riscv_vadd_vx_i32m1_m(meq, vnew, 1, vl);
        __riscv_vse32_v_i32m1(&trend[slot], vnew, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl_acc);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m1_u32m1(vmatch, vzero, vl_acc);
    uint32_t matches_u = 0;
    __riscv_vse32_v_u32m1(&matches_u, vred, 1);
    int matches = (int)matches_u;

    for (int k = 1; k < trend_len; ++k) {
        if (trend[k - 1] > 0 && trend[k] < trend[k - 1]) {
            trend[k] = trend[k - 1];
        }
    }

    return matches;
}
