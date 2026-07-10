/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2324
 * Dataset record id: teacher::codenet_54530bc89a9c8ab7_simple_seed::grounded_direct_v1
 * sample_id: codenet_54530bc89a9c8ab7_simple_seed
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
char *reverse(char *restrict s, int n) {
    for (int i = 0; i < n / 2; ++i) {
        int j = n - i - 1;
        char t = s[i];
        s[i] = s[j];
        s[j] = t;
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *reverse(char *restrict s, int n)
{
    if (n <= 1) {
        return s;
    }

    int left = 0;
    int right = n;

    while ((right - left) > 1) {
        size_t pairs = (size_t)(right - left) >> 1;
        if (pairs == 0) {
            break;
        }

        size_t vl = __riscv_vsetvl_e8m1(pairs);
        if (vl > 255) {
            vl = 255;
            vl = __riscv_vsetvl_e8m1(vl);
        }

        vuint8m1_t v_l = __riscv_vle8_v_u8m1((const uint8_t *)(s + left), vl);
        vuint8m1_t v_r = __riscv_vle8_v_u8m1((const uint8_t *)(s + right - (int)vl), vl);

        vuint8m1_t v_idx = __riscv_vid_v_u8m1(vl);
        vuint8m1_t v_ridx = __riscv_vrsub_vx_u8m1(v_idx, (uint8_t)(vl - 1), vl);

        vuint8m1_t v_lrev = __riscv_vrgather_vv_u8m1(v_l, v_ridx, vl);
        vuint8m1_t v_rrev = __riscv_vrgather_vv_u8m1(v_r, v_ridx, vl);

        __riscv_vse8_v_u8m1((uint8_t *)(s + left), v_rrev, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(s + right - (int)vl), v_lrev, vl);

        left += (int)vl;
        right -= (int)vl;
    }

    return s;
}
