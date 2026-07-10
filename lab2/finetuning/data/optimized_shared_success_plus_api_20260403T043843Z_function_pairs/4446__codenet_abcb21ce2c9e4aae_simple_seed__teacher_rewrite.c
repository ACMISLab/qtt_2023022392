/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4446
 * Dataset record id: teacher::codenet_abcb21ce2c9e4aae_simple_seed::grounded_direct_v1
 * sample_id: codenet_abcb21ce2c9e4aae_simple_seed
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
int find_max_price_after(const int *tax_before_sum, const int *tax_after_sum, int n, int price) {
    int max_price = 0;
    for (int i = 0; i < n; ++i) {
        int before = tax_before_sum[i];
        int after = tax_after_sum[i];
        if (before == price && after > max_price) {
            max_price = after;
        }
    }
    return max_price;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_max_price_after(const int *tax_before_sum, const int *tax_after_sum, int n, int price)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vmax = vzero;

    for (int i = 0; i < n; i += (int)vl) {
        size_t remaining = (size_t)(n - i);
        vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vint32m1_t vbefore = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(tax_before_sum + i), vl);
        vint32m1_t vafter = __riscv_vle32_v_i32m1_m(mvalid, (const int32_t *)(tax_after_sum + i), vl);

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vbefore, price, vl);
        meq = __riscv_vmand_mm_b32(meq, mvalid, vl);

        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vafter, meq, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vsel, vl);
    }

    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
