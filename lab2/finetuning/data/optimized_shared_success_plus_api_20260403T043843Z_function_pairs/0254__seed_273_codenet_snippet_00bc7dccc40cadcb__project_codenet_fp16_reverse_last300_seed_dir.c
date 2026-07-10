/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0254
 * Dataset record id: seed_273_codenet_snippet_00bc7dccc40cadcb
 * sample_id: seed_273_codenet_snippet_00bc7dccc40cadcb
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
void seed_fn_273_codenet_snip(const _Float16 *restrict arr, int n, long long k, int *restrict pre)
{
    long long logn = k < 41 ? k : 41;
    for (long long step = 0; step < logn; ++step) {
        for (int i = 1; i <= n; ++i) {
            float ai = (float)arr[i];
            float lx = (float)i - 0.5f - ai;
            float ry = (float)i + 0.5f + ai;
            int x = (int)lx;
            if ((float)x < lx) {
                x += 1;
            }
            int y = (int)ry;
            if (x < 0) {
                x = 0;
            }
            if (y > n) {
                y = n;
            }
            pre[x] += 1;
            pre[y + 1] -= 1;
        }
        for (int i = 1; i <= n + 3; ++i) {
            pre[i] = pre[i] + pre[i - 1];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_273_codenet_snip(const _Float16 *restrict arr, int n, long long k, int *restrict pre)
{
    long long logn = k < 41 ? k : 41;
    for (long long step = 0; step < logn; ++step) {
        for (int i = 1; i <= n; ++i) {
            float ai = (float)arr[i];
            float lx = (float)i - 0.5f - ai;
            float ry = (float)i + 0.5f + ai;
            int x = (int)lx;
            if ((float)x < lx) {
                x += 1;
            }
            int y = (int)ry;
            if (x < 0) {
                x = 0;
            }
            if (y > n) {
                y = n;
            }
            pre[x] += 1;
            pre[y + 1] -= 1;
        }
        int32_t carry = (int32_t)pre[0];
        for (int i = 1; i <= n + 3;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n + 4 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&pre[i], vl);

            vint32m1_t s = v;
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            for (size_t offset = 1; offset < vl; offset <<= 1) {
                vint32m1_t shifted = __riscv_vslideup_vx_i32m1(z, s, offset, vl);
                s = __riscv_vadd_vv_i32m1(s, shifted, vl);
            }

            s = __riscv_vadd_vx_i32m1(s, carry, vl);
            __riscv_vse32_v_i32m1((int32_t *)&pre[i], s, vl);

            vint32m1_t last = __riscv_vslidedown_vx_i32m1(s, vl - 1, vl);
            carry = __riscv_vmv_x_s_i32m1_i32(last);

            i += (int)vl;
        }
    }
}
