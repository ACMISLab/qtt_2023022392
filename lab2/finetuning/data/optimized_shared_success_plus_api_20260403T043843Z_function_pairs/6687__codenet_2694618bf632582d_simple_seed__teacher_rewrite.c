/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6687
 * Dataset record id: teacher::codenet_2694618bf632582d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2694618bf632582d_simple_seed
 * split: val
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
int mi(int Y, int M, int D, int *year_days) {
    int ans = ((Y % 3 == 0) ? 20 : ((M % 2 == 0) ? 19 : 20)) - D + 1;
    for (int m = M + 1; m <= 10; ++m) {
        ans += (Y % 3 == 0) ? 20 : ((m % 2 == 0) ? 19 : 20);
    }
    for (int y = Y + 1; y < 1000; ++y) {
        int idx = y - (Y + 1);
        int days = (y % 3 == 0) ? 200 : 195;
        year_days[idx] = days;
        ans += year_days[idx];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mi(int Y, int M, int D, int *year_days)
{
    int ans = ((Y % 3 == 0) ? 20 : ((M % 2 == 0) ? 19 : 20)) - D + 1;

    if (Y % 3 == 0) {
        ans += 20 * (10 - M);
    } else {
        for (int m = M + 1; m <= 10; ++m) {
            ans += (m % 2 == 0) ? 19 : 20;
        }
    }

    int n = 999 - Y;
    if (n > 0) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vdays = __riscv_vmv_v_x_i32m1(195, vl);
            __riscv_vse32_v_i32m1((int32_t *)year_days + i, vdays, vl);
            i += (int)vl;
        }

        int L = Y + 1;
        int rem = L % 3;
        int first = (rem == 0) ? L : (rem > 0 ? (L + (3 - rem)) : (L + (-rem)));
        int count = 0;
        if (first <= 999) {
            count = (999 - first) / 3 + 1;
            int idx0 = first - (Y + 1);
            long stride_bytes = 3L * (long)sizeof(int32_t);

            int c = 0;
            while (c < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));
                vint32m1_t v200 = __riscv_vmv_v_x_i32m1(200, vl);
                __riscv_vsse32_v_i32m1((int32_t *)year_days + idx0 + c * 3, stride_bytes, v200, vl);
                c += (int)vl;
            }
        }

        ans += 195 * n + 5 * count;
    }

    return ans;
}
