/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2472
 * Dataset record id: teacher::codenet_5993cae3bb0b03e9_simple_seed::grounded_direct_v1
 * sample_id: codenet_5993cae3bb0b03e9_simple_seed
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
int accumulate_stack_cells(const int *map, const int *vi, const int *vj, int count, int cols)
{
    int cnt = 0;
    while (count > 0) {
        int k = count - 1;
        cnt += map[vi[k] * cols + vj[k]];
        count = k;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stack_cells(const int *map, const int *vi, const int *vj, int count, int cols)
{
    if (count <= 0) {
        return 0;
    }

    size_t n = (size_t)count;
    size_t vl = __riscv_vsetvl_e32m1(n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = vacc;

    for (size_t i = 0; i < n; i += vl) {
        size_t remaining = n - i;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t v_vi = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(vi + i), vl);
        vint32m1_t v_vj = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(vj + i), vl);

        vint32m1_t v_idx = __riscv_vmul_vx_i32m1(v_vi, (int32_t)cols, vl);
        v_idx = __riscv_vadd_vv_i32m1(v_idx, v_vj, vl);

        vuint32m1_t v_off =
            __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(v_idx), 2, vl);

        vint32m1_t v_val = __riscv_vluxei32_v_i32m1_m(m, (const int32_t *)map, v_off, vl);
        v_val = __riscv_vmerge_vvm_i32m1(vzero, v_val, m, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, v_val, vl);
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vint32m1_t seed = __riscv_vmv_v_x_i32m1(0, vl1);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, seed, vl);
    int32_t sum;
    __riscv_vse32_v_i32m1(&sum, vres, vl1);
    return (int)sum;
}
