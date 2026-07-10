/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5859
 * Dataset record id: teacher::codenet_f68e559b96ae5a54_simple_seed::grounded_direct_v1
 * sample_id: codenet_f68e559b96ae5a54_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed(int maxnum, int *restrict isprime) {
    if (maxnum > 1) isprime[1] = 0;
    if (maxnum > 2) isprime[2] = 1;
    for (int i = 3; (long long)i * i < maxnum; i += 2) {
        for (int j = i + 2; j < maxnum; j += 2) {
            isprime[j] = (j % i == 0) ? 0 : isprime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int maxnum, int *restrict isprime)
{
    if (maxnum > 1) isprime[1] = 0;
    if (maxnum > 2) isprime[2] = 1;

    for (int i = 3; (long long)i * (long long)i < (long long)maxnum; i += 2) {
        int k = i + 2;
        while (k < maxnum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(maxnum - k));

            vint32m1_t v_old = __riscv_vle32_v_i32m1((const int32_t *)(isprime + k), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);

            vuint32m1_t vj_and1 = __riscv_vand_vx_u32m1(vj, 1u, vl);
            vbool32_t mask_odd = __riscv_vmsne_vx_u32m1_b32(vj_and1, 0u, vl);

            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vj, (uint32_t)i, vl);
            vbool32_t mask_div = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);

            vbool32_t mask = __riscv_vmand_mm_b32(mask_odd, mask_div, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_old, v_zero, mask, vl);

            __riscv_vse32_v_i32m1((int32_t *)(isprime + k), v_new, vl);
            k += (int)vl;
        }
    }
}
