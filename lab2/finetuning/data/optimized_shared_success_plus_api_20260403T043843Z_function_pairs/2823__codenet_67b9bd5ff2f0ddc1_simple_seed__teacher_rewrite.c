/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2823
 * Dataset record id: teacher::codenet_67b9bd5ff2f0ddc1_simple_seed::grounded_direct_v1
 * sample_id: codenet_67b9bd5ff2f0ddc1_simple_seed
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
void mark_prime_candidates(const int *x, int *out, int n) {
    int i = 0;
    while (i < n) {
        int v = x[i];
        int is_two = (v == 2);
        int is_odd_gt_two = (v > 2) && ((v & 1) != 0);
        out[i] = is_two || is_odd_gt_two;
        i += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(const int *x, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);

        vbool32_t is_two = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t gt_two = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t is_odd = __riscv_vmseq_vx_i32m1_b32(vlsb, 1, vl);

        vbool32_t odd_gt_two = __riscv_vmand_mm_b32(gt_two, is_odd, vl);
        vbool32_t mark = __riscv_vmor_mm_b32(is_two, odd_gt_two, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, mark, vl);
        __riscv_vse32_v_i32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
