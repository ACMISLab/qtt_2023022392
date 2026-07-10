/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5602
 * Dataset record id: teacher::codenet_e192c4bb4973db42_simple_seed::grounded_direct_v1
 * sample_id: codenet_e192c4bb4973db42_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void cal_digit_sum_f32(const long long *restrict v, float *restrict out, int n)
{
    for (int i = 0; i < n; ++i) {
        long long x = v[i];
        double res = 0.0;
        while (x > 0) {
            res += (double)(x % 10);
            x /= 10;
        }
        out[i] = (float)res;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void cal_digit_sum_f32(const long long *restrict v, float *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(v + i), vl);
        vx = __riscv_vmax_vx_i64m1(vx, 0, vl);
        vuint64m1_t x = __riscv_vreinterpret_v_i64m1_u64m1(vx);

        vuint64m1_t sum = __riscv_vmv_v_x_u64m1(0, vl);
        for (int it = 0; it < 19; ++it) {
            vuint64m1_t digit = __riscv_vremu_vx_u64m1(x, 10, vl);
            sum = __riscv_vadd_vv_u64m1(sum, digit, vl);
            x = __riscv_vdivu_vx_u64m1(x, 10, vl);
        }

        vfloat64m1_t sum_f64 = __riscv_vfcvt_f_xu_v_f64m1(sum, vl);
        vfloat32mf2_t sum_f32 = __riscv_vfncvt_f_f_w_f32mf2(sum_f64, vl);
        __riscv_vse32_v_f32mf2(out + i, sum_f32, vl);

        i += (int)vl;
    }
}
