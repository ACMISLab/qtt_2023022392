/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5665
 * Dataset record id: teacher::codenet_e65c168487ecb180_variant_a::grounded_direct_v1
 * sample_id: codenet_e65c168487ecb180_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int max_profit_one_transaction(const int *prices, int pricesSize) {
    if (prices == 0 || pricesSize <= 1) {
        return 0;
    }
    int maxCur = 0;
    int maxSoFar = 0;
    for (int i = 1; i < pricesSize; i++) {
        int candidate = maxCur + prices[i] - prices[i - 1];
        if (candidate > 0) {
            maxCur = candidate;
        } else {
            maxCur = 0;
        }
        if (maxCur > maxSoFar) {
            maxSoFar = maxCur;
        }
    }
    return maxSoFar;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_profit_one_transaction(const int *prices, int pricesSize)
{
    if (prices == 0 || pricesSize <= 1) {
        return 0;
    }

    int32_t pref = 0;
    int32_t min_pref = 0;
    int32_t best = 0;

    for (int i = 1; i < pricesSize; i += (int)__riscv_vsetvl_e32m1((size_t)(pricesSize - i))) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pricesSize - i));

        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(prices + i), vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prices + i - 1), vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

        vint32m1_t vsum = vdiff;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vzero, vsum, shift, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vshifted, vl);
        }

        vint32m1_t vp = __riscv_vadd_vx_i32m1(vsum, pref, vl);

        vint32m1_t vmin = vp;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vmin, vmin, shift, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vshifted, vl);
        }

        vint32m1_t vmin_pref = __riscv_vmv_v_x_i32m1(min_pref, vl);
        vint32m1_t vmin_excl = __riscv_vslideup_vx_i32m1(vmin_pref, vmin, 1, vl);
        vmin_excl = __riscv_vmin_vx_i32m1(vmin_excl, min_pref, vl);

        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vp, vmin_excl, vl);
        vcand = __riscv_vmax_vx_i32m1(vcand, 0, vl);

        vint32m1_t vmaxv = vcand;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vmaxv, vmaxv, shift, vl);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vshifted, vl);
        }

        int32_t pref_end =
            __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vp, vl - 1, vl));
        int32_t min_end =
            __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vmin, vl - 1, vl));
        int32_t best_chunk =
            __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vmaxv, vl - 1, vl));

        if (best_chunk > best) {
            best = best_chunk;
        }
        pref = pref_end;
        if (min_end < min_pref) {
            min_pref = min_end;
        }
    }

    return (int)best;
}
