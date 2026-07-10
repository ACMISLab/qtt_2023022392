/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5658
 * Dataset record id: teacher::codenet_e5d2ecc1e18a42d8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5d2ecc1e18a42d8_simple_seed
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
void snuke(const int *restrict in, float *restrict out, int n) {
    int i = 0;
    while (i < n) {
        int m = in[i];
        int s = 0;

        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;
        s += m % 10; m /= 10;

        out[i] = (float)in[i] / (float)s;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void snuke(const int *restrict in, float *restrict out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(in + i), vl);

        vint32m1_t vm = vk;
        vint32m1_t vs = __riscv_vmv_v_x_i32m1(0, vl);

        for (int r = 0; r < 10; ++r) {
            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vm, 10, vl);
            vs = __riscv_vadd_vv_i32m1(vs, vrem, vl);
            vm = __riscv_vdiv_vx_i32m1(vm, 10, vl);
        }

        vfloat32m1_t vk_f = __riscv_vfcvt_f_x_v_f32m1(vk, vl);
        vfloat32m1_t vs_f = __riscv_vfcvt_f_x_v_f32m1(vs, vl);
        vfloat32m1_t vout = __riscv_vfdiv_vv_f32m1(vk_f, vs_f, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
