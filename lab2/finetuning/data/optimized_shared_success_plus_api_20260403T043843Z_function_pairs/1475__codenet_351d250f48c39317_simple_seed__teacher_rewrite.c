/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1475
 * Dataset record id: teacher::codenet_351d250f48c39317_simple_seed::grounded_direct_v1
 * sample_id: codenet_351d250f48c39317_simple_seed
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
int count_change_coins(int price, const int *coin_values, int coin_count) {
    int used = 0;
    int remain = price;
    for (int i = 0; i < coin_count; ++i) {
        int coin = coin_values[i];
        if (coin > 0 && remain >= coin) {
            int take = remain / coin;
            used += take;
            remain -= take * coin;
        }
    }
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_change_coins(int price, const int *coin_values, int coin_count)
{
    int used = 0;
    int remain = price;

    if (coin_count <= 0)
        return 0;

    const int32_t *coins = (const int32_t *)coin_values;

    for (int i = 0; i < coin_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(coin_count - i));

        vint32m1_t vcoins = __riscv_vle32_v_i32m1(coins + i, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcoins, 0, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vcoins, remain, vl);
        vbool32_t usable = __riscv_vmand_mm_b32(mpos, mle, vl);

        if (__riscv_vcpop_m_b32(usable, vl) == 0) {
            i += (int)vl;
            continue;
        }

        for (size_t j = 0; j < vl; ++j) {
            int coin = (int)coins[i + (int)j];
            if (coin > 0 && remain >= coin) {
                int take = remain / coin;
                used += take;
                remain -= take * coin;
                if (remain == 0)
                    return used;
            }
        }

        i += (int)vl;
    }

    return used;
}
