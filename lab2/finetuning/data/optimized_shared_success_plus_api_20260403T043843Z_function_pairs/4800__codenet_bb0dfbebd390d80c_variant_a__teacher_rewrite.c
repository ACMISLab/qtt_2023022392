/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4800
 * Dataset record id: teacher::codenet_bb0dfbebd390d80c_variant_a::grounded_direct_v1
 * sample_id: codenet_bb0dfbebd390d80c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int uppercase_inplace(char *arr, int n) {
    int changed = 0;
    for (int i = 0; i < n; ++i) {
        if (arr[i] >= 'a' && arr[i] <= 'z') {
            arr[i] = (char)(arr[i] - ('a' - 'A'));
            changed += 1;
        }
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int uppercase_inplace(char *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t i = 0;
    const size_t n_sz = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e8m1(n_sz);
    vuint32m4_t v_changed = __riscv_vmv_v_x_u32m4(0, vlmax);
    const vuint32m4_t v_ones = __riscv_vmv_v_x_u32m4(1, vlmax);

    while (i < n_sz) {
        size_t vl = __riscv_vsetvl_e8m1(n_sz - i);

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(arr + i), vl);
        vuint8m1_t v_diff = __riscv_vsub_vx_u8m1(v, (uint8_t)'a', vl);
        vbool8_t m_lower = __riscv_vmsltu_vx_u8m1_b8(v_diff, (uint8_t)26, vl);

        vuint8m1_t v_up = __riscv_vsub_vx_u8m1(v, (uint8_t)('a' - 'A'), vl);
        __riscv_vse8_v_u8m1_m(m_lower, (uint8_t *)(arr + i), v_up, vl);

        v_changed = __riscv_vadd_vv_u32m4_m(m_lower, v_changed, v_ones, vl);

        i += vl;
    }

    vuint32m1_t v_zero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t v_sum = __riscv_vredsum_vs_u32m4_u32m1(v_changed, v_zero, vlmax);
    uint32_t sum_lane[1];
    __riscv_vse32_v_u32m1(sum_lane, v_sum, 1);
    return (int)sum_lane[0];
}
