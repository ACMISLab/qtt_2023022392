/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3739
 * Dataset record id: teacher::codenet_8ff99d92d8af32a0_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ff99d92d8af32a0_simple_seed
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
int parse(const char *restrict a, int n) {
    int b = 0;
    for (int i = 0; i < n; ++i) {
        b = b * 10 + (int)a[i] - 48;
    }
    return b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse(const char *restrict a, int n)
{
    if (n <= 0) {
        return 0;
    }

    static const int32_t pow10[10] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000
    };

    static const uint32_t weights[10][9] = {
        { 0 },
        { 1, 0, 0, 0, 0, 0, 0, 0, 0 },
        { 10, 1, 0, 0, 0, 0, 0, 0, 0 },
        { 100, 10, 1, 0, 0, 0, 0, 0, 0 },
        { 1000, 100, 10, 1, 0, 0, 0, 0, 0 },
        { 10000, 1000, 100, 10, 1, 0, 0, 0, 0 },
        { 100000, 10000, 1000, 100, 10, 1, 0, 0, 0 },
        { 1000000, 100000, 10000, 1000, 100, 10, 1, 0, 0 },
        { 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1, 0 },
        { 100000000, 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1 },
    };

    int b = 0;
    int i = 0;
    while (i < n) {
        int remaining = n - i;
        int k = remaining < 9 ? remaining : 9;
        size_t vl = __riscv_vsetvl_e8m1((size_t)k);

        vuint8m1_t vch = __riscv_vle8_v_u8m1((const uint8_t *)(a + i), vl);
        vch = __riscv_vsub_vx_u8m1(vch, (uint8_t)48, vl);

        vuint16m2_t d16 = __riscv_vwaddu_vx_u16m2(vch, 0, vl);
        vuint32m4_t d32 = __riscv_vwaddu_vx_u32m4(d16, 0, vl);

        vuint32m4_t w = __riscv_vle32_v_u32m4(&weights[k][0], vl);
        vuint32m4_t prod = __riscv_vmul_vv_u32m4(d32, w, vl);

        vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, 1);
        vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(prod, acc, vl);

        uint32_t val;
        __riscv_vse32_v_u32m1(&val, red, 1);

        b = b * (int)pow10[k] + (int)val;
        i += k;
    }

    return b;
}
