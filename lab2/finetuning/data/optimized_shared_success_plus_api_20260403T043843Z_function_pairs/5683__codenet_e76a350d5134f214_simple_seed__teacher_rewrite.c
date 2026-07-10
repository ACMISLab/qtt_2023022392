/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5683
 * Dataset record id: teacher::codenet_e76a350d5134f214_simple_seed::grounded_direct_v1
 * sample_id: codenet_e76a350d5134f214_simple_seed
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
int maximize_taxed_pair_price(const int *tax_before, const int *tax_after, int price) {
    int max_price = 0;
    for (int one_price = 1; one_price < price; ++one_price) {
        int other_price = price - one_price;
        if (other_price > 0 && tax_before[one_price] + tax_before[other_price] == price) {
            int price_after = tax_after[one_price] + tax_after[other_price];
            if (price_after > max_price) {
                max_price = price_after;
            }
        }
    }
    return max_price;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_taxed_pair_price(const int *tax_before, const int *tax_after, int price)
{
    if (price <= 1) {
        return 0;
    }

    const int32_t *tb = (const int32_t *)tax_before;
    const int32_t *ta = (const int32_t *)tax_after;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < price; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(price - i));

        vint32m1_t vtb_i = __riscv_vle32_v_i32m1(tb + i, vl);
        vint32m1_t vta_i = __riscv_vle32_v_i32m1(ta + i, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_i = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t idx_j = __riscv_vrsub_vx_u32m1(idx_i, (uint32_t)price, vl);
        vuint32m1_t off_j = __riscv_vmul_vx_u32m1(idx_j, (uint32_t)4, vl);

        vint32m1_t vtb_j = __riscv_vloxei32_v_i32m1(tb, off_j, vl);
        vint32m1_t vta_j = __riscv_vloxei32_v_i32m1(ta, off_j, vl);

        vint32m1_t vbefore = __riscv_vadd_vv_i32m1(vtb_i, vtb_j, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vbefore, (int32_t)price, vl);

        vint32m1_t vafter = __riscv_vadd_vv_i32m1(vta_i, vta_j, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vzero, vafter, m, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
