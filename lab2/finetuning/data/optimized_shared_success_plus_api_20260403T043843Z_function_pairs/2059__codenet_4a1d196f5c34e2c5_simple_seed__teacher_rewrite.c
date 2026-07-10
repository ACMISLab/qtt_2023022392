/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2059
 * Dataset record id: teacher::codenet_4a1d196f5c34e2c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a1d196f5c34e2c5_simple_seed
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
int accumulate_from_split(const char *restrict s, int n, int i) {
    int temp = 0;
    for (int j = i; j < n; ++j) {
        temp += s[j];
    }
    for (int j = i - 1; j >= 0; --j) {
        temp += s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_from_split(const char *restrict s, int n, int i)
{
    int temp = 0;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);

    {
        const char *base = s + i;
        int len = n - i;
        if (len > 0) {
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
            int pos = 0;
            while (pos < len) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(len - pos));
                vint8m1_t v8 = __riscv_vle8_v_i8m1((const int8_t *)(base + pos), vl);
                vint16m2_t v16 = __riscv_vwadd_vx_i16m2(v8, (int8_t)0, vl);
                vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, (int16_t)0, vl);
                vacc = __riscv_vadd_vv_i32m4(vacc, v32, vl);
                pos += (int)vl;
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, (size_t)1);
            vint32m1_t r = __riscv_vredsum_vs_i32m4_i32m1(vacc, z, vlmax);
            int32_t sum;
            __riscv_vse32_v_i32m1(&sum, r, (size_t)1);
            temp += (int)sum;
        }
    }

    {
        const char *base = s;
        int len = i;
        if (len > 0) {
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
            int pos = 0;
            while (pos < len) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(len - pos));
                vint8m1_t v8 = __riscv_vle8_v_i8m1((const int8_t *)(base + pos), vl);
                vint16m2_t v16 = __riscv_vwadd_vx_i16m2(v8, (int8_t)0, vl);
                vint32m4_t v32 = __riscv_vwadd_vx_i32m4(v16, (int16_t)0, vl);
                vacc = __riscv_vadd_vv_i32m4(vacc, v32, vl);
                pos += (int)vl;
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, (size_t)1);
            vint32m1_t r = __riscv_vredsum_vs_i32m4_i32m1(vacc, z, vlmax);
            int32_t sum;
            __riscv_vse32_v_i32m1(&sum, r, (size_t)1);
            temp += (int)sum;
        }
    }

    return temp;
}
