/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6060
 * Dataset record id: teacher::codenet_4cc0b246605f8dc1_simple_seed::whitelist_strict_v1
 * sample_id: codenet_4cc0b246605f8dc1_simple_seed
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
void prime_like_inplace(int *x, int n) {
    for (int i = 0; i < n; ++i) {
        int v = x[i];
        int is_two = (v == 2);
        int odd_candidate = (v > 2) && (v % 2 != 0);
        int not_divisible_by_three = (v % 3 != 0);
        x[i] = is_two || (odd_candidate && not_divisible_by_three);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_like_inplace(int *x, int n) {
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t is_two = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t gt_two = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t is_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

        vbool32_t odd_candidate = __riscv_vmand_mm_b32(gt_two, is_odd, vl);

        vint32m1_t rem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t not_div3 = __riscv_vmsne_vx_i32m1_b32(rem3, 0, vl);

        vbool32_t prime_like = __riscv_vmand_mm_b32(odd_candidate, not_div3, vl);
        prime_like = __riscv_vmor_mm_b32(is_two, prime_like, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(vzero, 1, prime_like, vl);
        __riscv_vse32_v_i32m1((int32_t *)(x + i), out, vl);

        i += (int)vl;
    }
}
