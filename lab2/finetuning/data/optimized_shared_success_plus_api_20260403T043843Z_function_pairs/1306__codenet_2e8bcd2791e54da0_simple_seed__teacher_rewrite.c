/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1306
 * Dataset record id: teacher::codenet_2e8bcd2791e54da0_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e8bcd2791e54da0_simple_seed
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
void mark_odd_candidate(const int *input, int n, int *output){
    for(int i = 0; i < n; ++i){
        int v = input[i];
        output[i] = (v > 1) && ((v % 2) != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_odd_candidate(const int *input, int n, int *output)
{
    if (n <= 0) return;

    const int32_t *in = (const int32_t *)input;
    int32_t *out = (int32_t *)output;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1(in + i, vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_gt1, m_odd, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);

        __riscv_vse32_v_i32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
