/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0719
 * Dataset record id: teacher::codenet_0b63a7bb7ed59cdc_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b63a7bb7ed59cdc_simple_seed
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
void simple_seed(float *a, float *b, int times) {
    int width = 2 * times;
    for (int i = 0; i < times; i++) {
        for (int j = 0; j < times; j++) {
            int idx = j * width + (i - j + times);
            a[idx] += 1.0f;
            b[idx] += 1.0f;
        }
    }
    return;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(float *a, float *b, int times)
{
    int width = 2 * times;
    if (times <= 0) {
        return;
    }

    if (a == b) {
        for (int j = 0; j < times; j++) {
            float *pa = a + (j * width + (times - j));
            int n = times;
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
                vfloat32m8_t v = __riscv_vle32_v_f32m8(pa + i, vl);
                v = __riscv_vfadd_vf_f32m8(v, 2.0f, vl);
                __riscv_vse32_v_f32m8(pa + i, v, vl);
                i += (int)vl;
            }
        }
        return;
    }

    for (int j = 0; j < times; j++) {
        float *pa = a + (j * width + (times - j));
        float *pb = b + (j * width + (times - j));
        int n = times;

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));

            vfloat32m8_t va = __riscv_vle32_v_f32m8(pa + i, vl);
            va = __riscv_vfadd_vf_f32m8(va, 1.0f, vl);
            __riscv_vse32_v_f32m8(pa + i, va, vl);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(pb + i, vl);
            vb = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(pb + i, vb, vl);

            i += (int)vl;
        }
    }
}
