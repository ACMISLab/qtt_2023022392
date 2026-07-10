/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5627
 * Dataset record id: teacher::codenet_e300468599b99adb_simple_seed::grounded_direct_v1
 * sample_id: codenet_e300468599b99adb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int sum_reachable_costs(const int *cost, int count, int inf_marker) {
    int total = 0;
    for (int i = 0; i < count; ++i) {
        if (*(cost + i) == inf_marker) {
            continue;
        }
        total += *(cost + i);
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_reachable_costs(const int *cost, int count, int inf_marker) {
    if (count <= 0) {
        return 0;
    }

    size_t n = (size_t)count;
    size_t vl = __riscv_vsetvl_e32m1(n);

    size_t i = 0;
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    const int32_t *base = (const int32_t *)cost;

    for (; i + vl <= n; i += vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)inf_marker, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, inc, vl);
    }

    int sum_tail = 0;
    int cnt_tail = 0;
    for (; i < n; ++i) {
        int v = cost[i];
        sum_tail += v;
        cnt_tail += (v == inf_marker);
    }

    vint32m1_t vsum_r = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    vint32m1_t vcnt_r = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl);

    int32_t sum_vec = 0;
    int32_t cnt_vec = 0;
    size_t one = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum_vec, vsum_r, one);
    __riscv_vse32_v_i32m1(&cnt_vec, vcnt_r, one);

    int total_sum = (int)sum_vec + sum_tail;
    int total_cnt = (int)cnt_vec + cnt_tail;
    total_sum -= inf_marker * total_cnt;
    return total_sum;
}
