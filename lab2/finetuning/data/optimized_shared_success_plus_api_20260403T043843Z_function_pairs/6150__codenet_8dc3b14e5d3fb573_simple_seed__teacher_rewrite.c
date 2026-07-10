/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6150
 * Dataset record id: teacher::codenet_8dc3b14e5d3fb573_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8dc3b14e5d3fb573_simple_seed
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
void build_numbers_from_digits(const char *restrict a, const char *restrict b, int n, int *restrict x_out, int *restrict y_out) {
    int x = 0;
    int y = 0;
    for (int i = 0; i < n; ++i) {
        x += a[i] - '0';
        x *= 10;
        y += b[i] - '0';
        y *= 10;
    }
    x /= 10;
    y /= 10;
    *x_out = x;
    *y_out = y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_numbers_from_digits(const char *restrict a, const char *restrict b, int n, int *restrict x_out, int *restrict y_out)
{
    if (n <= 0) {
        *x_out = 0;
        *y_out = 0;
        return;
    }

    int32_t pow10[n];
    int32_t da[n];
    int32_t db[n];

    int64_t p = 1;
    for (int i = n - 1; i >= 0; --i) {
        pow10[i] = (int32_t)p;
        p *= 10;
    }
    for (int i = 0; i < n; ++i) {
        da[i] = (int32_t)(a[i] - '0');
        db[i] = (int32_t)(b[i] - '0');
    }

    const size_t vl = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vint64m2_t vacc_x = __riscv_vmv_v_x_i64m2(0, vl);
    vint64m2_t vacc_y = __riscv_vmv_v_x_i64m2(0, vl);

    for (int i = 0; i < n; i += (int)vl) {
        const size_t remaining = (size_t)(n - i);
        const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        const vint32m1_t vpow = __riscv_vle32_v_i32m1_m(mask, pow10 + i, vl);
        const vint32m1_t va = __riscv_vle32_v_i32m1_m(mask, da + i, vl);
        const vint32m1_t vb = __riscv_vle32_v_i32m1_m(mask, db + i, vl);

        const vint64m2_t prod_x = __riscv_vwmul_vv_i64m2(va, vpow, vl);
        const vint64m2_t prod_y = __riscv_vwmul_vv_i64m2(vb, vpow, vl);

        vacc_x = __riscv_vadd_vv_i64m2_m(mask, vacc_x, prod_x, vl);
        vacc_y = __riscv_vadd_vv_i64m2_m(mask, vacc_y, prod_y, vl);
    }

    const vint64m1_t red0 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vx = __riscv_vredsum_vs_i64m2_i64m1(vacc_x, red0, vl);
    const vint64m1_t vy = __riscv_vredsum_vs_i64m2_i64m1(vacc_y, red0, vl);

    *x_out = (int)__riscv_vmv_x_s_i64m1_i64(vx);
    *y_out = (int)__riscv_vmv_x_s_i64m1_i64(vy);
}
